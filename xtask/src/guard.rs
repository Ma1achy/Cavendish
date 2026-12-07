//! What keeps a test tier from freezing the machine it runs on (the build PC's hard reset of
//! 6 December 2026, when two tiers ran at once): the memory-aware job count, and the lock that
//! lets one tier run at a time.
//!
//! Three rules, stated once here and in `docs/slices/S25.md` §7 ("Memory-safe tiers"):
//!
//! 1. **Budget.** A tier may use `budget` bytes of RAM at its peak: 12 GB by default (half of the
//!    owner's 24 GB), `CAV_MEM_GB` to change it. It is never more than the physical memory that is
//!    available when the tier starts, less [`RESERVE_BYTES`] for the desktop.
//! 2. **Slots.** nextest's test threads are slots of [`SLOT_BYTES`] each; the tier gets as many as
//!    fit in the budget (and at most the cores less two). A heavy test says in
//!    `.config/nextest.toml` how many slots it takes (`threads-required`), so that the slots in
//!    use never add up to more than the budget; the very heavy run alone, in the `whole-machine`
//!    group. cargo gets one job per [`JOB_BYTES`] likewise.
//! 3. **One tier at a time.** [`acquire`] takes a lock in the temporary directory that every
//!    `cargo xtask` on this machine shares; the second waits, and says so.
//!
//! `CAV_JOBS` still overrides the counts, and is taken on trust: it is the owner's word.

use std::fs::{File, OpenOptions, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Duration;

/// The memory one nextest slot (one test thread) is planned to hold, bytes. A test that is lighter
/// than this takes one slot; a heavier one takes `ceil(peak / SLOT_BYTES)` through
/// `threads-required`. Set from the per-test peaks measured in `docs/slices/S25.md` §7: the median
/// test peaks at 18 MB, the heaviest at 1.8 GB (which then take several slots).
pub const SLOT_BYTES: u64 = 512 * MIB;
/// The memory one cargo job (rustc, or the linker) is planned to hold, bytes. See §7 of S25.
pub const JOB_BYTES: u64 = 2048 * MIB;
/// What is left to the desktop and the other programs: never planned for, bytes.
pub const RESERVE_BYTES: u64 = 3072 * MIB;
/// The default budget for a tier's peak, bytes: half of a 24 GB machine.
pub const DEFAULT_BUDGET_BYTES: u64 = 12 * 1024 * MIB;

const MIB: u64 = 1024 * 1024;

/// What a tier will run with, and why.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct Plan {
    /// nextest's `--test-threads`, that is the slots a tier has.
    pub threads: usize,
    /// cargo's `-j`.
    pub jobs: usize,
    /// One line for the owner: what was chosen and what limited it.
    pub note: String,
}

/// How many jobs cargo and nextest may run at once without regard to memory: `CAV_JOBS` when it is
/// a number from 1 up, else the machine's `cores` less two, at least one.
pub fn jobs(cores: usize, asked: Option<&str>) -> usize {
    asked
        .and_then(|a| a.trim().parse::<usize>().ok())
        .filter(|n| *n >= 1)
        .unwrap_or(cores.saturating_sub(2).max(1))
}

/// The budget for a tier's peak, bytes: `CAV_MEM_GB` (a number above zero, gigabytes, 2^30 bytes)
/// if given, else [`DEFAULT_BUDGET_BYTES`]; then held to what is available less the reserve, and
/// to at least one slot.
pub fn budget(asked_gb: Option<&str>, available: Option<u64>) -> u64 {
    let asked = asked_gb
        .and_then(|g| g.trim().parse::<f64>().ok())
        .filter(|g| g.is_finite() && *g > 0.0)
        .map_or(DEFAULT_BUDGET_BYTES, |g| (g * 1024.0 * MIB as f64) as u64);
    match available {
        Some(free) => asked.min(free.saturating_sub(RESERVE_BYTES)),
        None => asked,
    }
    .max(SLOT_BYTES)
}

/// The threads and jobs for a machine of `cores` with `available` bytes of physical memory free
/// (`None` when it could not be read), under `CAV_JOBS` and `CAV_MEM_GB` as given.
///
/// With `CAV_JOBS` set, that count is used for both and the memory is only reported. Otherwise
/// each is the cores less two, lowered to what the budget holds, never below one.
pub fn choose(
    cores: usize,
    available: Option<u64>,
    cav_jobs: Option<&str>,
    cav_mem_gb: Option<&str>,
) -> Plan {
    let by_cores = jobs(cores, None);
    let gib = |bytes: u64| bytes as f64 / (1024.0 * MIB as f64);
    let budget = budget(cav_mem_gb, available);
    let seen = available.map_or("unreadable".to_owned(), |b| format!("{:.1} GB free", gib(b)));
    if let Some(n) = cav_jobs.and_then(|a| a.trim().parse::<usize>().ok()).filter(|n| *n >= 1) {
        return Plan {
            threads: n,
            jobs: n,
            note: format!(
                "{n} test threads and {n} cargo jobs (CAV_JOBS; memory {seen}, budget not applied)"
            ),
        };
    }
    let threads = by_cores.min((budget / SLOT_BYTES).max(1) as usize);
    let cargo_jobs = by_cores.min((budget / JOB_BYTES).max(1) as usize);
    let limit = if threads < by_cores || cargo_jobs < by_cores {
        "lowered to fit the memory budget"
    } else {
        "cores less two"
    };
    Plan {
        threads,
        jobs: cargo_jobs,
        note: format!(
            "{threads} test threads and {cargo_jobs} cargo jobs ({limit}; {cores} cores, memory {seen}, \
             budget {:.1} GB at {} MB a thread and {} MB a job)",
            gib(budget),
            SLOT_BYTES / MIB,
            JOB_BYTES / MIB
        ),
    }
}

/// The plan for this machine, made on the first call (after the lock is held, so that it sees what
/// the tier ahead of this one has freed) and kept.
pub fn plan() -> &'static Plan {
    static PLAN: OnceLock<Plan> = OnceLock::new();
    PLAN.get_or_init(|| {
        choose(
            std::thread::available_parallelism().map_or(1, std::num::NonZero::get),
            available_memory(),
            std::env::var("CAV_JOBS").ok().as_deref(),
            std::env::var("CAV_MEM_GB").ok().as_deref(),
        )
    })
}

/// Physical memory available now, bytes: on Linux `MemAvailable` (held to the cgroup's limit when
/// there is one), on Windows what `Win32_OperatingSystem` calls free. `None` where neither can be
/// read; the tier then goes by cores alone, and says so.
pub fn available_memory() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let free = parse_meminfo(&std::fs::read_to_string("/proc/meminfo").ok()?)?;
        let room = std::fs::read_to_string("/sys/fs/cgroup/memory.max")
            .ok()
            .and_then(|max| max.trim().parse::<u64>().ok())
            .map(|max| {
                let used = std::fs::read_to_string("/sys/fs/cgroup/memory.current")
                    .ok()
                    .and_then(|u| u.trim().parse::<u64>().ok())
                    .unwrap_or(0);
                max.saturating_sub(used)
            });
        Some(room.map_or(free, |room| room.min(free)))
    }
    #[cfg(windows)]
    {
        let output = crate::gentle("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory",
            ])
            .output()
            .ok()?;
        let kib = String::from_utf8_lossy(&output.stdout).trim().parse::<u64>().ok()?;
        Some(kib * 1024)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        None
    }
}

/// `MemAvailable` from the text of `/proc/meminfo`, bytes; `None` when the line is missing or not
/// a number of kibibytes.
#[cfg(any(target_os = "linux", test))]
pub fn parse_meminfo(text: &str) -> Option<u64> {
    let line = text.lines().find(|l| l.starts_with("MemAvailable:"))?;
    let mut words = line.split_whitespace().skip(1);
    let kib = words.next()?.parse::<u64>().ok()?;
    (words.next() == Some("kB")).then_some(kib * 1024)
}

/// The one-tier-at-a-time lock, held while this value lives. Released when it drops, and by the
/// operating system if the process is killed, so a crash leaves no stale lock.
pub struct TierLock {
    _file: File,
    holder: PathBuf,
}

impl Drop for TierLock {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.holder);
    }
}

/// The lock file every `cargo xtask` on this machine shares, in the temporary directory (not
/// `target/`: a second checkout, or a worktree, is the same machine). Overridable by
/// `CAV_LOCK_FILE`, for the tests of the lock.
pub fn lock_path() -> PathBuf {
    std::env::var_os("CAV_LOCK_FILE")
        .map_or_else(|| std::env::temp_dir().join("cavendish-xtask.lock"), PathBuf::from)
}

/// The side file that says who holds `lock` (the lock file itself cannot be read while it is
/// held, on Windows).
fn holder_path(lock: &Path) -> PathBuf {
    let mut name = lock.as_os_str().to_owned();
    name.push(".holder");
    PathBuf::from(name)
}

/// Takes the lock at `path` if nobody holds it; `Ok(None)` when somebody does. `what` is written
/// beside it, for whoever waits.
///
/// # Errors
/// When the lock file cannot be opened or locked for another reason than being held.
pub fn try_acquire(path: &Path, what: &str) -> Result<Option<TierLock>, String> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| format!("opening the tier lock {}: {e}", path.display()))?;
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => return Ok(None),
        Err(TryLockError::Error(e)) => return Err(format!("locking {}: {e}", path.display())),
    }
    let holder = holder_path(path);
    let _ = std::fs::write(&holder, format!("pid {}: cargo xtask {what}\n", std::process::id()));
    Ok(Some(TierLock { _file: file, holder }))
}

/// Takes the lock at `path`, waiting for it if another tier holds it: `say` is called once, with a
/// line that names the holder, when it has to wait.
///
/// # Errors
/// As [`try_acquire`].
pub fn acquire(path: &Path, what: &str, mut say: impl FnMut(&str)) -> Result<TierLock, String> {
    let mut told = false;
    loop {
        if let Some(lock) = try_acquire(path, what)? {
            if told {
                say("the other tier has finished: starting");
            }
            return Ok(lock);
        }
        if !told {
            let who = std::fs::read_to_string(holder_path(path)).unwrap_or_default();
            let who = who.trim();
            say(&format!(
                "another xtask tier is running on this machine ({}); waiting for it to finish \
                 (two at once is what froze the build PC)",
                if who.is_empty() { "holder not recorded" } else { who }
            ));
            told = true;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
}

/// Whether a command of xtask's takes the lock: every one that builds or tests, not help, the
/// hook installer, the stray lister, or the web server that runs until it is stopped.
pub fn needs_lock(args: &[&str]) -> bool {
    !matches!(args, [] | ["help" | "--help" | "-h" | "hooks" | "strays", ..] | ["web", "serve", ..])
}

/// The margin on a test's measured peak, for the owner's 12 cores (a test that spreads over
/// `cav_sim::pool` keeps a scratch per thread and was measured on four) and for the allocator.
#[cfg(test)]
pub const MARGIN: f64 = 1.5;

/// The slots a test of measured peak `peak` bytes takes in `.config/nextest.toml`
/// (`threads-required`): `ceil(MARGIN x peak / SLOT_BYTES)`, at least one.
#[cfg(test)]
pub fn slots_required(peak: u64) -> usize {
    ((peak as f64 * MARGIN / SLOT_BYTES as f64).ceil() as usize).max(1)
}

/// The name of the variable a tier sets in what it starts, so that an `xtask` run inside it (a
/// test that calls one) does not wait for the lock its own parent holds.
pub const LOCKED_ENV: &str = "CAV_XTASK_LOCKED";

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1024 * MIB;

    #[test]
    fn the_job_cap_is_cores_less_two_unless_asked() {
        assert_eq!(jobs(12, None), 10);
        assert_eq!(jobs(2, None), 1);
        assert_eq!(jobs(1, None), 1);
        assert_eq!(jobs(12, Some("3")), 3);
        assert_eq!(jobs(12, Some("0")), 10, "zero is not a count of jobs");
        assert_eq!(jobs(12, Some("many")), 10);
    }

    #[test]
    fn the_owners_pc_gets_fewer_threads_than_cores_when_its_memory_is_short() {
        // The build PC: 12 cores, 24 GB. With 20 GB free the 12 GB budget holds 24 slots and 6
        // jobs: the cores less two (10) limit the tests, memory limits cargo.
        let roomy = choose(12, Some(20 * GB), None, None);
        assert_eq!(roomy.threads, 10);
        assert_eq!(roomy.jobs, 6);
        // With 8 GB free: 8 less the 3 GB reserve is 5 GB: 10 slots, 2 jobs.
        let short = choose(12, Some(8 * GB), None, None);
        assert_eq!((short.threads, short.jobs), (10, 2));
        // With 4 GB free: 1 GB left: two slots, one job.
        let tight = choose(12, Some(4 * GB), None, None);
        assert_eq!((tight.threads, tight.jobs), (2, 1));
        // With nothing to spare: still one of each, never zero.
        let none = choose(12, Some(GB), None, None);
        assert_eq!((none.threads, none.jobs), (1, 1));
        // Control: the plan is a function of memory. The same cores with more memory give more.
        assert!(roomy.jobs > short.jobs && short.jobs > tight.jobs);
        assert!(roomy.threads > tight.threads);
        assert!(tight.note.contains("lowered to fit the memory budget"), "{}", tight.note);
        assert!(roomy.note.contains("GB free"), "{}", roomy.note);
    }

    #[test]
    fn the_planned_peak_never_exceeds_the_budget() {
        // The rule's own invariant, over a sweep of machines: slots and jobs, at their planned
        // memory, fit in the budget (except the one slot and the one job that are always given).
        for cores in [1, 2, 4, 8, 12, 32] {
            for free in (1..=64).map(|g| g * GB / 2) {
                let plan = choose(cores, Some(free), None, None);
                let held = budget(None, Some(free));
                assert!(plan.threads >= 1 && plan.jobs >= 1);
                assert!(plan.threads <= jobs(cores, None));
                if plan.threads > 1 {
                    assert!(plan.threads as u64 * SLOT_BYTES <= held, "{cores} cores, {free} free");
                }
                if plan.jobs > 1 {
                    assert!(plan.jobs as u64 * JOB_BYTES <= held, "{cores} cores, {free} free");
                }
                assert!(held <= DEFAULT_BUDGET_BYTES.max(SLOT_BYTES));
            }
        }
        // Control: a budget that were not applied would give the cores' count, which here is over.
        assert!(jobs(12, None) as u64 * JOB_BYTES > budget(None, Some(8 * GB)));
    }

    #[test]
    fn cav_jobs_is_an_override_and_the_budget_is_settable() {
        let forced = choose(12, Some(4 * GB), Some("9"), None);
        assert_eq!((forced.threads, forced.jobs), (9, 9), "the owner's word");
        assert!(forced.note.contains("CAV_JOBS"), "{}", forced.note);
        // Control: a CAV_JOBS that is not a count is ignored, as before.
        assert_eq!(choose(12, Some(20 * GB), Some("many"), None), choose(12, Some(20 * GB), None, None));
        assert_eq!(choose(12, Some(20 * GB), Some("0"), None), choose(12, Some(20 * GB), None, None));
        // CAV_MEM_GB raises or lowers the budget, but not past what is free.
        assert_eq!(budget(Some("4"), Some(30 * GB)), 4 * GB);
        assert_eq!(budget(Some("40"), Some(30 * GB)), 30 * GB - RESERVE_BYTES);
        assert_eq!(budget(Some("junk"), Some(30 * GB)), DEFAULT_BUDGET_BYTES);
        assert_eq!(budget(Some("-3"), None), DEFAULT_BUDGET_BYTES);
        assert_eq!(budget(None, None), DEFAULT_BUDGET_BYTES, "unreadable memory: the default budget");
        assert!(choose(12, None, None, None).note.contains("unreadable"));
    }

    #[test]
    fn memory_is_read_from_meminfo_in_kibibytes() {
        let text = "MemTotal:       24576000 kB\nMemFree:         1000 kB\nMemAvailable:   16777216 kB\n";
        assert_eq!(parse_meminfo(text), Some(16 * GB));
        // Control: a missing line, a wrong unit and a non-number are not guessed at.
        assert_eq!(parse_meminfo("MemFree: 10 kB\n"), None);
        assert_eq!(parse_meminfo("MemAvailable: 10 MB\n"), None);
        assert_eq!(parse_meminfo("MemAvailable: lots kB\n"), None);
        if cfg!(any(target_os = "linux", windows)) {
            assert!(available_memory().is_some_and(|b| b > 0), "this machine's memory can be read");
        }
    }

    fn scratch(name: &str) -> PathBuf {
        let path = std::env::temp_dir().join(format!("cav-xtask-lock-test-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&path);
        path
    }

    #[test]
    fn a_second_tier_cannot_take_the_lock_until_the_first_lets_go() {
        let path = scratch("second");
        let first = try_acquire(&path, "quick").unwrap().expect("nobody holds it");
        assert!(try_acquire(&path, "slow").unwrap().is_none(), "held: the second does not get it");
        assert!(std::fs::read_to_string(holder_path(&path)).unwrap().contains("cargo xtask quick"));
        drop(first);
        // Control: once released, the same call gets it.
        let second = try_acquire(&path, "slow").unwrap().expect("released");
        drop(second);
        assert!(!holder_path(&path).exists(), "the holder note goes with the lock");
        // Control: a different lock file is a different lock.
        let other = scratch("other");
        let a = try_acquire(&path, "a").unwrap().unwrap();
        let b = try_acquire(&other, "b").unwrap();
        assert!(b.is_some(), "locks on different files do not meet");
        drop((a, b));
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_file(&other);
    }

    #[test]
    fn the_second_tier_waits_and_says_so_and_then_goes() {
        let path = scratch("wait");
        let first = try_acquire(&path, "oracle").unwrap().unwrap();
        let said = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let waiter = {
            let (path, said, done) = (path.clone(), said.clone(), done.clone());
            std::thread::spawn(move || {
                let lock = acquire(&path, "gpu", |line| said.lock().unwrap().push(line.to_owned())).unwrap();
                done.store(true, std::sync::atomic::Ordering::SeqCst);
                drop(lock);
            })
        };
        std::thread::sleep(Duration::from_millis(700));
        assert!(!done.load(std::sync::atomic::Ordering::SeqCst), "it must still be waiting");
        {
            let said = said.lock().unwrap();
            assert_eq!(said.len(), 1, "{said:?}");
            assert!(said[0].contains("waiting") && said[0].contains("cargo xtask oracle"), "{said:?}");
        }
        drop(first);
        waiter.join().unwrap();
        assert!(done.load(std::sync::atomic::Ordering::SeqCst));
        assert_eq!(said.lock().unwrap().len(), 2, "told once that it waits, once that it goes");
        // Control: with nobody holding the lock, `acquire` says nothing at all.
        let quiet = std::sync::Mutex::new(0);
        drop(acquire(&path, "quick", |_| *quiet.lock().unwrap() += 1).unwrap());
        assert_eq!(*quiet.lock().unwrap(), 0);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn the_lock_is_for_tiers_and_builds_not_for_help_or_the_server() {
        for args in
            [&["quick"][..], &["gpu"], &["slow"], &["oracle"], &["validate", "--report"], &["test", "x"]]
        {
            assert!(needs_lock(args), "{args:?}");
        }
        for args in [&[][..], &["help"], &["hooks"], &["strays", "--stop"], &["web", "serve"]] {
            assert!(!needs_lock(args), "{args:?}");
        }
        // Control: `web build` and the `web` tier compile, so they wait their turn.
        assert!(needs_lock(&["web"]) && needs_lock(&["web", "build"]));
    }

    /// The `[[profile.default.overrides]]` of the memory section of the nextest configuration, as
    /// `(the names its filter picks, its threads-required)`.
    fn memory_overrides(config: &str) -> Vec<(Vec<String>, usize)> {
        let section = config.split("# ---- Memory").nth(1).expect("the memory section");
        let mut found = Vec::new();
        let mut filter = String::new();
        for line in section.lines() {
            if let Some(f) = line.strip_prefix("filter = '") {
                filter = f.trim_end_matches('\'').to_owned();
            } else if let Some(n) = line.strip_prefix("threads-required = ") {
                let names = filter
                    .split(" | ")
                    .filter_map(|t| t.strip_prefix("test(")?.strip_suffix(')'))
                    .filter(|n| !n.starts_with('/'))
                    .map(str::to_owned)
                    .collect();
                found.push((names, n.trim().parse().expect("a count")));
            }
        }
        found
    }

    #[test]
    fn a_test_takes_the_slots_its_measured_peak_and_the_margin_call_for() {
        let mb = |m: u64| m * MIB;
        assert_eq!(slots_required(mb(18)), 1, "the median test: one slot");
        assert_eq!(slots_required(mb(340)), 1);
        assert_eq!(slots_required(mb(343)), 2);
        assert_eq!(slots_required(mb(1647)), 5);
        assert_eq!(slots_required(mb(1787)), 6);
        assert_eq!(slots_required(0), 1);
        // Control: the margin matters. Without it 1,787 MB would be 4 slots, and 1.5 x 4 x 512 MB
        // would be short of the memory the test measured on four cores, scaled to twelve.
        assert!(slots_required(mb(1787)) as u64 * SLOT_BYTES >= mb(1787) * 3 / 2);
    }

    #[test]
    fn the_nextest_config_gives_each_measured_heavy_test_its_slots() {
        // The peaks measured for docs/slices/S25.md section 7, MB (debug build, 4 cores): the tests
        // of the quick, slow and validate tiers over 340 MB. The configuration must hold each at
        // the slots the rule gives it; a test left out of it freezes the next PC.
        let measured: [(&str, u64); 16] = [
            ("slow_the_rings_miss_their_tolerance_at_half_the_radii", 1787),
            ("slow_the_read_is_the_same_on_any_thread_count_on_town", 1675),
            ("the_cells_a_box_overlaps_are_brute_force", 1647),
            ("slow_the_world_store_is_bounded", 1638),
            ("slow_scenes_with_a_world_keep_their_bits_and_sum_their_channels", 1588),
            ("validation_slow_the_walk_is_within_its_ledger", 1250),
            ("validation_slow_the_walk_s_ledger_is_within_its_tolerance", 1249),
            ("validation_slow_the_walk_s_ledger_is_not_vacuous", 1236),
            ("slow_held_out_w3", 1231),
            ("validation_slow_the_rings_reproduce_their_tolerance", 1092),
            ("slow_turning_nothing_changes_nothing_in_a_world", 1084),
            ("slow_the_forward_store_stays_within_its_budget", 926),
            ("slow_the_octree_after_an_edit_is_a_fresh_build_on_town", 908),
            ("wl_o4_scoped_update_bounds_reaches_and_matches_fresh_build", 843),
            ("slow_the_whole_town_is_read", 814),
            ("slow_a_figure_is_bounded_in_series_and_its_data_is_streamed", 488),
        ];
        let config = include_str!("../../.config/nextest.toml");
        let overrides = memory_overrides(config);
        let slots_of = |name: &str| {
            overrides.iter().find(|(names, _)| names.iter().any(|n| n == name)).map(|(_, slots)| *slots)
        };
        for (name, peak) in measured {
            assert_eq!(slots_of(name), Some(slots_required(peak * MIB)), "{name} at {peak} MB");
        }
        // Control: a name that is not in the configuration is found by no override.
        assert_eq!(slots_of("a_test_that_nobody_measured"), None);
        // No test asks for more than the budget holds: a count above it would never start.
        for (names, slots) in &overrides {
            assert!(*slots as u64 * SLOT_BYTES <= DEFAULT_BUDGET_BYTES / 2, "{names:?} takes {slots}");
            assert!(*slots >= 2, "{names:?}: one slot is what a test has without a line");
        }
    }

    #[test]
    fn every_test_the_memory_section_names_exists() {
        // A renamed test would leave its line matching nothing and the test unguarded. Each name
        // must be in the sources (a test may be made by a macro, so not necessarily after `fn`).
        fn functions(dir: &Path, into: &mut String) {
            for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    functions(&path, into);
                } else if path.extension().is_some_and(|e| e == "rs") {
                    into.push_str(&std::fs::read_to_string(&path).unwrap_or_default());
                }
            }
        }
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut all = String::new();
        functions(&root.join("crates"), &mut all);
        let config = include_str!("../../.config/nextest.toml");
        let named: Vec<String> = memory_overrides(config).into_iter().flat_map(|(names, _)| names).collect();
        assert!(named.len() >= 20, "the section names its tests: {}", named.len());
        for name in &named {
            assert!(all.contains(name.as_str()), "{name}");
        }
        // Control: the check can fail.
        assert!(!all.contains("slow_a_test_that_was_renamed_away"));
    }
}
