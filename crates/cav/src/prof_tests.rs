//! Verification and control-arm tests for `TASK-S25-36` (`PR-P1` GPU extension, `PR-P4`, `PR-P5`,
//! `PR-P6a`, `PR-P6b`, and `PR-P7`; `docs/research/profiler.md` §§2.1, 5, 11).

use std::collections::{BTreeMap, BTreeSet};
use std::hint::black_box;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use cav_prof::check::{
    ATTRIBUTION_FLOOR, TOP_TWO_SELF_SHARE_FLOOR, check_grain_rule, check_snapshot_clock_and_nesting,
    evaluate_frame_l1_attribution, evaluate_tower_attribution,
};
use cav_prof::scripts::{COUNTER_RULES, CounterRule, ScriptMode, work_counters};
use cav_prof::{
    CounterClass, Level, State, enter_manual_span_for_test, reset, snapshot, with_muted_callsites, with_state,
};

use crate::bench::{self, FlythroughOptions, ReadMode};

pub(crate) static PROF_SUITE_LOCK: Mutex<()> = Mutex::new(());

struct SpinnerGuard {
    stop: Arc<AtomicBool>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for SpinnerGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Spawns `count` background CPU spinner threads to load cores during `f`, joining them on return
/// or unwind.
fn with_core_spinners<R>(count: usize, f: impl FnOnce() -> R) -> R {
    let stop = Arc::new(AtomicBool::new(false));
    let mut handles = Vec::with_capacity(count);
    for i in 0..count {
        let flag = Arc::clone(&stop);
        handles.push(
            std::thread::Builder::new()
                .name(format!("test-spinner-{i}"))
                .spawn(move || {
                    let mut x = 0x1234_5678_9abc_def0u64 ^ (i as u64);
                    while !flag.load(Ordering::Relaxed) {
                        x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
                        std::hint::spin_loop();
                    }
                    black_box(x);
                })
                .expect("spawn test spinner"),
        );
    }
    let _guard = SpinnerGuard { stop, handles };
    f()
}

// ============================================================================
// PR-P4: Bidirectional source <-> `docs/profile/spans.md` catalogue parser
// ============================================================================

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ExtractedSites {
    spans: BTreeMap<String, Level>,
    counters: BTreeSet<String>,
    gauges: BTreeSet<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CatalogueCounterRow {
    subsystem: String,
    unit: String,
    classes: [CounterClass; 5],
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct ParsedCatalogue {
    spans: BTreeMap<String, Level>,
    counters: BTreeMap<String, CatalogueCounterRow>,
    gauges: BTreeSet<String>,
}

/// Strips `//` comments, `/* ... */` comments, and `#[cfg(...test...)]` items from Rust source so
/// macro callsites in production code can be scanned across single-line and multi-line invocations.
fn strip_comments_and_cfg_test(src: &str) -> String {
    // First remove line and block comments while preserving string literals, then strip
    // `#[cfg(...test...)]` items/blocks by brace/semicolon balance.
    let bytes = src.as_bytes();
    let mut clean = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut in_str = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_str {
            clean.push(b as char);
            if b == b'\\' && i + 1 < bytes.len() {
                clean.push(bytes[i + 1] as char);
                i += 2;
                continue;
            }
            if b == b'"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        if b == b'"' {
            in_str = true;
            clean.push('"');
            i += 1;
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'/' {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if b == b'/' && i + 1 < bytes.len() && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i + 1 < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    if bytes[i] == b'\n' {
                        clean.push('\n');
                    }
                    i += 1;
                }
            }
            continue;
        }
        clean.push(b as char);
        i += 1;
    }

    // Strip `#[cfg(test)]` / `#[cfg(all(test, ...))]` items.
    let mut out = String::with_capacity(clean.len());
    let mut brace_depth: i32 = 0;
    let mut pending_test_cfg = false;
    let mut skip_until_depth: Option<i32> = None;

    for raw_line in clean.lines() {
        let trimmed = raw_line.trim();
        let compact: String = trimmed.chars().filter(|c| !c.is_whitespace()).collect();
        if skip_until_depth.is_none()
            && (compact.starts_with("#[cfg(test)]")
                || compact.starts_with("#[cfg(all(test,")
                || compact.starts_with("#[cfg(all(feature=\"prof\",test))]"))
        {
            pending_test_cfg = true;
        }

        let mut opens = 0i32;
        let mut closes = 0i32;
        let mut s_lit = false;
        let lb = trimmed.as_bytes();
        let mut k = 0usize;
        while k < lb.len() {
            if s_lit {
                if lb[k] == b'\\' {
                    k += 2;
                    continue;
                }
                if lb[k] == b'"' {
                    s_lit = false;
                }
            } else if lb[k] == b'"' {
                s_lit = true;
            } else if lb[k] == b'{' {
                opens += 1;
            } else if lb[k] == b'}' {
                closes += 1;
            }
            k += 1;
        }

        if let Some(target_depth) = skip_until_depth {
            brace_depth += opens - closes;
            if brace_depth <= target_depth {
                skip_until_depth = None;
            }
            continue;
        }

        if pending_test_cfg {
            if trimmed.starts_with("#[") {
                brace_depth += opens - closes;
                continue;
            }
            if opens > closes {
                skip_until_depth = Some(brace_depth);
                brace_depth += opens - closes;
                pending_test_cfg = false;
                continue;
            }
            if trimmed.ends_with(';') || (opens > 0 && opens == closes) {
                brace_depth += opens - closes;
                pending_test_cfg = false;
                continue;
            }
            continue;
        }

        brace_depth += opens - closes;
        out.push_str(raw_line);
        out.push('\n');
    }
    out
}

fn first_string_literal(s: &str) -> Option<String> {
    let start = s.find('"')? + 1;
    let rest = &s[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_owned())
}

fn scan_sites_in_source(file_label: &str, raw_src: &str, into: &mut ExtractedSites) -> Result<(), String> {
    let clean = strip_comments_and_cfg_test(raw_src);
    for (prefix, kind) in
        [("cav_prof::span!(", "span"), ("cav_prof::count!(", "count"), ("cav_prof::gauge!(", "gauge")]
    {
        let mut search_from = 0usize;
        while let Some(rel) = clean[search_from..].find(prefix) {
            let args_start = search_from + rel + prefix.len();
            let rest = &clean[args_start..];
            let mut depth = 1i32;
            let mut in_str = false;
            let mut end_idx = None;
            let rb = rest.as_bytes();
            let mut k = 0usize;
            while k < rb.len() {
                if in_str {
                    if rb[k] == b'\\' {
                        k += 2;
                        continue;
                    }
                    if rb[k] == b'"' {
                        in_str = false;
                    }
                } else if rb[k] == b'"' {
                    in_str = true;
                } else if rb[k] == b'(' {
                    depth += 1;
                } else if rb[k] == b')' {
                    depth -= 1;
                    if depth == 0 {
                        end_idx = Some(k);
                        break;
                    }
                }
                k += 1;
            }
            let Some(end_rel) = end_idx else {
                return Err(format!("{file_label}: unclosed `{prefix}` invocation"));
            };
            let args = rest[..end_rel].trim();
            let name = first_string_literal(args)
                .ok_or_else(|| format!("{file_label}: `{prefix}{args})` has no string literal name"))?;
            match kind {
                "span" => {
                    let before_quote = args.split('"').next().unwrap_or_default().trim();
                    let level = if before_quote.starts_with("L0") {
                        Level::L0
                    } else if before_quote.starts_with("L2") {
                        Level::L2
                    } else {
                        Level::L1
                    };
                    if let Some(&prev) = into.spans.get(&name)
                        && prev != level
                    {
                        return Err(format!(
                            "{file_label}: span `{name}` used with conflicting levels {prev:?} and {level:?}"
                        ));
                    }
                    into.spans.insert(name, level);
                }
                "count" => {
                    into.counters.insert(name);
                }
                "gauge" => {
                    into.gauges.insert(name);
                }
                _ => unreachable!(),
            }
            search_from = args_start + end_rel + 1;
        }
    }
    Ok(())
}

fn scan_workspace_sites(workspace_root: &Path) -> Result<ExtractedSites, String> {
    let crates_dir = workspace_root.join("crates");
    let mut out = ExtractedSites::default();
    let entries = std::fs::read_dir(&crates_dir).map_err(|e| e.to_string())?;
    for crate_entry in entries.flatten() {
        let crate_path = crate_entry.path();
        if !crate_path.is_dir() {
            continue;
        }
        let crate_name = crate_path.file_name().unwrap().to_string_lossy().into_owned();
        if crate_name == "cav-prof" {
            // `cav-prof` defines the macros themselves, not engine instrumentation sites.
            continue;
        }
        let mut stack = vec![crate_path.join("src")];
        while let Some(dir) = stack.pop() {
            let Ok(dir_entries) = std::fs::read_dir(&dir) else { continue };
            for f in dir_entries.flatten() {
                let p = f.path();
                let fname = p.file_name().unwrap().to_string_lossy().into_owned();
                if p.is_dir() {
                    if fname != "tests" {
                        stack.push(p);
                    }
                } else if p.extension().is_some_and(|e| e == "rs") && !fname.ends_with("tests.rs") {
                    let src = std::fs::read_to_string(&p).map_err(|e| e.to_string())?;
                    scan_sites_in_source(&p.display().to_string(), &src, &mut out)?;
                }
            }
        }
    }
    Ok(out)
}

fn unquote_cell(cell: &str) -> &str {
    cell.trim().trim_matches('`')
}

fn parse_class_cell(cell: &str) -> Result<CounterClass, String> {
    match unquote_cell(cell) {
        "work" => Ok(CounterClass::Work),
        "state" => Ok(CounterClass::State),
        other => Err(format!("invalid counter class cell `{other}` (expected `work` or `state`)")),
    }
}

fn extract_section<'a>(md: &'a str, begin: &str, end: &str) -> Result<&'a str, String> {
    let (_, after) = md.split_once(begin).ok_or_else(|| format!("missing `{begin}` marker in spans.md"))?;
    let (body, _) = after.split_once(end).ok_or_else(|| format!("missing `{end}` marker in spans.md"))?;
    Ok(body)
}

fn parse_catalogue_markdown(md: &str) -> Result<ParsedCatalogue, String> {
    let mut cat = ParsedCatalogue::default();

    let spans_sec = extract_section(md, "<!-- BEGIN_SPANS_TABLE -->", "<!-- END_SPANS_TABLE -->")?;
    for line in spans_sec.lines() {
        let t = line.trim();
        if !t.starts_with('|') || t.contains("|---") || t.starts_with("| Name ") {
            continue;
        }
        let cols: Vec<&str> = t.trim_matches('|').split('|').map(str::trim).collect();
        if cols.len() < 5 {
            return Err(format!("malformed span row `{t}`"));
        }
        let name = unquote_cell(cols[0]).to_owned();
        let level = match unquote_cell(cols[1]) {
            "L0" => Level::L0,
            "L1" => Level::L1,
            "L2" => Level::L2,
            other => return Err(format!("span `{name}` has unknown level `{other}`")),
        };
        if cat.spans.insert(name.clone(), level).is_some() {
            return Err(format!("duplicate span `{name}` in catalogue"));
        }
    }

    let counters_sec = extract_section(md, "<!-- BEGIN_COUNTERS_TABLE -->", "<!-- END_COUNTERS_TABLE -->")?;
    for line in counters_sec.lines() {
        let t = line.trim();
        if !t.starts_with('|') || t.contains("|---") || t.starts_with("| Name ") {
            continue;
        }
        let cols: Vec<&str> = t.trim_matches('|').split('|').map(str::trim).collect();
        if cols.len() < 9 {
            return Err(format!("malformed counter row `{t}`"));
        }
        let name = unquote_cell(cols[0]).to_owned();
        let row = CatalogueCounterRow {
            subsystem: unquote_cell(cols[1]).to_owned(),
            unit: unquote_cell(cols[2]).to_owned(),
            classes: [
                parse_class_cell(cols[3])?,
                parse_class_cell(cols[4])?,
                parse_class_cell(cols[5])?,
                parse_class_cell(cols[6])?,
                parse_class_cell(cols[7])?,
            ],
        };
        if cat.counters.insert(name.clone(), row).is_some() {
            return Err(format!("duplicate counter `{name}` in catalogue"));
        }
    }

    let gauges_sec = extract_section(md, "<!-- BEGIN_GAUGES_TABLE -->", "<!-- END_GAUGES_TABLE -->")?;
    for line in gauges_sec.lines() {
        let t = line.trim();
        if !t.starts_with('|') || t.contains("|---") || t.starts_with("| Name ") {
            continue;
        }
        let cols: Vec<&str> = t.trim_matches('|').split('|').map(str::trim).collect();
        if cols.len() < 4 {
            return Err(format!("malformed gauge row `{t}`"));
        }
        let name = unquote_cell(cols[0]).to_owned();
        if !cat.gauges.insert(name.clone()) {
            return Err(format!("duplicate gauge `{name}` in catalogue"));
        }
    }

    Ok(cat)
}

fn verify_catalogue_bidirectional(
    sites: &ExtractedSites,
    cat: &ParsedCatalogue,
    rules: &[CounterRule],
) -> Result<(), Vec<String>> {
    let mut errs = Vec::new();

    // 1. Spans: code <-> catalogue (names + levels)
    for (name, &code_lvl) in &sites.spans {
        match cat.spans.get(name) {
            None => errs.push(format!("span `{name}` ({code_lvl:?}) in code is missing from spans.md")),
            Some(&cat_lvl) if cat_lvl != code_lvl => errs.push(format!(
                "span `{name}` level mismatch: code has {code_lvl:?}, spans.md has {cat_lvl:?}"
            )),
            Some(_) => {}
        }
    }
    for name in cat.spans.keys() {
        if !sites.spans.contains_key(name) {
            errs.push(format!("span `{name}` in spans.md does not exist in production code"));
        }
    }

    // 2. Counters: code <-> catalogue <-> `cav_prof::scripts::COUNTER_RULES`
    let cat_counter_names: BTreeSet<String> = cat.counters.keys().cloned().collect();
    for name in &sites.counters {
        if !cat_counter_names.contains(name) {
            errs.push(format!("counter `{name}` in code is missing from spans.md"));
        }
    }
    for name in &cat_counter_names {
        if !sites.counters.contains(name) {
            errs.push(format!("counter `{name}` in spans.md does not exist in production code"));
        }
    }

    let rules_map: BTreeMap<&str, &CounterRule> = rules.iter().map(|r| (r.name, r)).collect();
    for (name, row) in &cat.counters {
        match rules_map.get(name.as_str()) {
            None => errs.push(format!("counter `{name}` in spans.md is missing from COUNTER_RULES")),
            Some(r) => {
                let expected = [
                    r.class_for(ScriptMode::Read),
                    r.class_for(ScriptMode::Bake),
                    r.class_for(ScriptMode::FlythroughDrain),
                    r.class_for(ScriptMode::FlythroughAsync),
                    r.class_for(ScriptMode::Exec),
                ];
                if row.classes != expected || row.subsystem != r.subsystem || row.unit != r.unit {
                    errs.push(format!(
                        "counter `{name}` metadata/script-rule mismatch: spans.md={row:?}, COUNTER_RULES={r:?}"
                    ));
                }
            }
        }
    }
    for r in rules {
        if !cat.counters.contains_key(r.name) {
            errs.push(format!("COUNTER_RULES entry `{}` is missing from spans.md", r.name));
        }
    }

    // 3. Gauges: code <-> catalogue
    for name in &sites.gauges {
        if !cat.gauges.contains(name) {
            errs.push(format!("gauge `{name}` in code is missing from spans.md"));
        }
    }
    for name in &cat.gauges {
        if !sites.gauges.contains(name) {
            errs.push(format!("gauge `{name}` in spans.md does not exist in production code"));
        }
    }

    if errs.is_empty() { Ok(()) } else { Err(errs) }
}

#[test]
fn pr_p4_catalogue_matches_every_workspace_span_counter_and_gauge() {
    let workspace_root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("crates/cav sits two levels below workspace root");
    let spans_md_path = workspace_root.join("docs").join("profile").join("spans.md");
    let spans_md = std::fs::read_to_string(&spans_md_path).expect("read docs/profile/spans.md");

    let sites = scan_workspace_sites(workspace_root).expect("scan workspace callsites");
    let cat = parse_catalogue_markdown(&spans_md).expect("parse docs/profile/spans.md");
    assert!(sites.spans.len() >= 45, "scanned spans: {}", sites.spans.len());
    assert_eq!(sites.counters.len(), 49, "scanned counters: {:?}", sites.counters);
    assert_eq!(sites.gauges.len(), 5, "scanned gauges: {:?}", sites.gauges);

    if let Err(errs) = verify_catalogue_bidirectional(&sites, &cat, COUNTER_RULES) {
        panic!("PR-P4 catalogue mismatch:\n{}", errs.join("\n"));
    }

    // Failing control 1: a span added in code with no catalogue line fails.
    let mut uncatalogued_sites = sites.clone();
    scan_sites_in_source(
        "synthetic.rs",
        "fn hot() {\n    cav_prof::span!(L1, \"rogue.uncatalogued_span\");\n}\n",
        &mut uncatalogued_sites,
    )
    .unwrap();
    let ctrl1 = verify_catalogue_bidirectional(&uncatalogued_sites, &cat, COUNTER_RULES)
        .expect_err("PR-P4 control 1 must reject uncatalogued span in code");
    assert!(ctrl1.iter().any(|e| e.contains("rogue.uncatalogued_span")), "{ctrl1:?}");

    // Failing control 2: a catalogue line with no callsite in code fails.
    let mut stale_cat = cat.clone();
    stale_cat.spans.insert("ghost.removed_from_code".to_owned(), Level::L1);
    let ctrl2 = verify_catalogue_bidirectional(&sites, &stale_cat, COUNTER_RULES)
        .expect_err("PR-P4 control 2 must reject unused catalogue entry");
    assert!(ctrl2.iter().any(|e| e.contains("ghost.removed_from_code")), "{ctrl2:?}");

    // Failing control 3: wrong level or wrong per-script counter class fails.
    let mut wrong_level = cat.clone();
    wrong_level.spans.insert("octree.build".to_owned(), Level::L2);
    assert!(verify_catalogue_bidirectional(&sites, &wrong_level, COUNTER_RULES).is_err());

    let mut wrong_rule = cat;
    wrong_rule.counters.get_mut("gpu.draw_calls").unwrap().classes[3] = CounterClass::Work;
    assert!(verify_catalogue_bidirectional(&sites, &wrong_rule, COUNTER_RULES).is_err());
}

// ============================================================================
// PR-P5: `work.*` determinism across 1 / 8 threads and core spinners + controls
// ============================================================================

fn build_town_octree(spec: &cav_sim::SceneSpec) -> (cav_sim::world::World, cav_sim::world::octree::Octree) {
    use cav_sim::world::{self, octree::Octree};
    let world_spec = spec.world.as_ref().expect("scene has world");
    let w = world::World::new(world_spec);
    let octree = Octree::build_on(8, &w, &|| false).unwrap().expect("not cancelled");
    (w, octree)
}

fn run_tower_read_on_octree(
    spec: &cav_sim::SceneSpec,
    w: &cav_sim::world::World,
    octree: &cav_sim::world::octree::Octree,
    tower_idx: usize,
    tolerance: f64,
) -> (Vec<cav_sim::world::inner::ChunkTree>, cav_sim::world::walk::Aim, cav_sim::world::TowerRead) {
    use cav_core::Vec3;
    use cav_sim::world::{self, local, walk};

    let world_spec = spec.world.as_ref().expect("scene has world");
    let readers = cav_sim::read::Readers::new(spec);
    let reader = readers.of(tower_idx);
    let share = world::work_share(spec);
    let base = Vec3::from_array(spec.array.towers[tower_idx].position);
    let aim = walk::Aim {
        base,
        height: spec.array.instrument_of(tower_idx).tower_height,
        per: world::radians_per_kg_m(reader, base, 0.0),
        tolerance: (1.0 - local::LOCAL_SHARE) * tolerance,
        bubble: world_spec.read.radius,
        max_work: world::max_work(reader, share),
        max_nodes: walk::MAX_CUT_NODES,
        rule: walk::Rule::Multipole,
    };
    let mut trees = Vec::new();
    let cut = walk::walk_into(octree, &aim, w, &mut trees, &|| false).unwrap().expect("cut");
    let read = world::read_tower(octree, &trees, reader, &aim, 0.0, tolerance, cut, share).unwrap();
    (trees, aim, read)
}

fn run_single_tower_read(
    spec: &cav_sim::SceneSpec,
    tower_idx: usize,
    tolerance: f64,
) -> (usize, cav_sim::world::TowerRead) {
    use cav_sim::world::{self, octree::Octree};

    let world_spec = spec.world.as_ref().expect("scene has world");
    let w = world::World::new(world_spec);
    let octree = Octree::build(&w, &|| false).unwrap().expect("not cancelled");
    let (_, _, read) = run_tower_read_on_octree(spec, &w, &octree, tower_idx, tolerance);
    (octree.len(), read)
}

#[test]
fn pr_p5_work_counters_are_thread_and_load_independent_and_match_ledger() {
    let _lock = PROF_SUITE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);

    // 1a. Full `octree.build` + `walk` + `read_tower` on `world-box` at 1, 8, and 8 + 2 spinners.
    let wbox = cav_sim::dev::world_box();
    let run_full_wbox = |threads: usize, spinners: usize| {
        reset();
        let out = with_state(State::Counters, || {
            cav_sim::pool::on_threads(threads, || {
                if spinners > 0 {
                    with_core_spinners(spinners, || run_single_tower_read(&wbox, 0, 1e-4))
                } else {
                    run_single_tower_read(&wbox, 0, 1e-4)
                }
            })
        });
        (out, snapshot())
    };
    let ((wb_oct_1, wb_read_1), snap_wb1) = run_full_wbox(1, 0);
    let ((wb_oct_8, wb_read_8), snap_wb8) = run_full_wbox(8, 0);
    let ((_, wb_read_spin), snap_wbspin) = run_full_wbox(8, 2);
    assert_eq!(wb_oct_1, wb_oct_8);
    assert_eq!(wb_read_1.gradiometer.to_bits(), wb_read_8.gradiometer.to_bits());
    assert_eq!(wb_read_1.gradiometer.to_bits(), wb_read_spin.gradiometer.to_bits());
    assert_eq!(work_counters(&snap_wb1, ScriptMode::Read), work_counters(&snap_wb8, ScriptMode::Read));
    assert_eq!(work_counters(&snap_wb1, ScriptMode::Read), work_counters(&snap_wbspin, ScriptMode::Read));
    assert_eq!(work_counters(&snap_wb1, ScriptMode::Read)["octree.nodes_built"], wb_oct_1 as u64);

    // 1b. `town` tower 1 (`tau = 1e-2`) walk + chunk opening + leaf quadrature at 1, 8, and 8 + 2 spinners.
    let town = cav_sim::load("town").expect("load town");
    let (town_w, town_oct) = build_town_octree(&town);
    let run_read_cfg = |threads: usize, spinners: usize| {
        reset();
        let out = with_state(State::Counters, || {
            cav_sim::pool::on_threads(threads, || {
                if spinners > 0 {
                    with_core_spinners(spinners, || {
                        run_tower_read_on_octree(&town, &town_w, &town_oct, 0, 1e-2).2
                    })
                } else {
                    run_tower_read_on_octree(&town, &town_w, &town_oct, 0, 1e-2).2
                }
            })
        });
        (out, snapshot())
    };

    let (read_1, snap_r1) = run_read_cfg(1, 0);
    let (read_8, snap_r8) = run_read_cfg(8, 0);
    let (read_spin, snap_rspin) = run_read_cfg(8, 2);

    assert_eq!(read_1.gradiometer.to_bits(), read_8.gradiometer.to_bits());
    assert_eq!(read_1.gradiometer.to_bits(), read_spin.gradiometer.to_bits());

    let w_r1 = work_counters(&snap_r1, ScriptMode::Read);
    let w_r8 = work_counters(&snap_r8, ScriptMode::Read);
    let w_rspin = work_counters(&snap_rspin, ScriptMode::Read);
    assert_eq!(w_r1, w_r8, "read work.* counters differed between 1 and 8 threads");
    assert_eq!(w_r1, w_rspin, "read work.* counters differed under two spinner-loaded cores");

    // Exact match against the cut/ledger's leaves, nodes, and opened chunks:
    assert_eq!(w_r1["read.leaves_read"], read_1.cut.leaves);
    assert_eq!(w_r1["read.nodes_visited"], read_1.cut.nodes() as u64);
    assert_eq!(w_r1["read.chunks_opened"], read_1.cut.opened.len() as u64);
    assert!(w_r1["read.kernel_calls"] > 0 && w_r1["read.series_terms"] >= w_r1["read.kernel_series"]);

    // Failing control 1: `pool.steals` declared `work` MUST fail between 1 and 8 threads!
    let steals_1 = snap_r1.counters.iter().find(|c| c.name == "pool.steals").map_or(0, |c| c.value);
    let steals_8 = snap_r8.counters.iter().find(|c| c.name == "pool.steals").map_or(0, |c| c.value);
    assert_eq!(steals_1, 0, "1-thread run never spawns helper lanes");
    assert!(steals_8 > 0, "8-thread run steals blocks across helper lanes");
    let mut misclassified_1 = w_r1.clone();
    let mut misclassified_8 = w_r8.clone();
    misclassified_1.insert("pool.steals", steals_1);
    misclassified_8.insert("pool.steals", steals_8);
    assert_ne!(
        misclassified_1, misclassified_8,
        "PR-P5 control 1 failed: steals counter declared work must differ across thread counts"
    );

    // 2. `bake` script (`signal` over `world-box`) at 1, 8, and 8 + 2 spinners, matched to WorldLedger.
    let run_bake_cfg = |threads: usize, spinners: usize| {
        reset();
        let sig = with_state(State::Counters, || {
            cav_sim::pool::on_threads(threads, || {
                if spinners > 0 {
                    with_core_spinners(spinners, || cav_sim::read::signal(&wbox).unwrap())
                } else {
                    cav_sim::read::signal(&wbox).unwrap()
                }
            })
        });
        (sig, snapshot())
    };
    let (sig_1, snap_b1) = run_bake_cfg(1, 0);
    let (sig_8, snap_b8) = run_bake_cfg(8, 0);
    let (sig_spin, snap_bspin) = run_bake_cfg(8, 2);
    assert_eq!(sig_1.gradiometer, sig_8.gradiometer);
    assert_eq!(sig_1.gradiometer, sig_spin.gradiometer);

    let w_b1 = work_counters(&snap_b1, ScriptMode::Bake);
    let w_b8 = work_counters(&snap_b8, ScriptMode::Bake);
    let w_bspin = work_counters(&snap_bspin, ScriptMode::Bake);
    assert_eq!(w_b1, w_b8, "bake work.* counters differed between 1 and 8 threads");
    assert_eq!(w_b1, w_bspin, "bake work.* counters differed under 2 spinner threads");

    let ledger = sig_1.world.as_ref().expect("world-box produces WorldLedger");
    let ledger_leaves: u64 = ledger.towers.iter().map(|t| t.leaves).sum();
    let ledger_nodes: u64 = ledger.towers.iter().map(|t| (t.accepted + t.blocks + t.opened) as u64).sum();
    assert_eq!(w_b1["read.leaves_read"], ledger_leaves);
    assert_eq!(w_b1["read.nodes_visited"], ledger_nodes);
    assert_eq!(w_b1["bake.shots"], sig_1.clock.len() as u64);
    assert_eq!(w_b1["bake.steps"], cav_sim::read::sources(&wbox).len() as u64);

    // 3. Synchronous drained vs asynchronous camera streaming loop (`FlythroughDrain` vs `FlythroughAsync`).
    let run_camera_stream = |threads: usize, spinners: usize, drain: bool, pace_ms: u64| {
        reset();
        with_state(State::Counters, || {
            cav_sim::pool::on_threads(threads, || {
                let body = || {
                    let mut engine = cav_engine::Engine::new();
                    engine.hold_workers(true);
                    engine.set_background_streaming(!drain);
                    engine.apply(cav_engine::Command::load(wbox.clone())).unwrap();
                    for step in 0..5usize {
                        let (target, yaw, pitch, distance) = bench::path(step as f64 * 0.12, 0.2);
                        engine
                            .apply(cav_engine::Command::View(cav_engine::ViewCommand::Camera {
                                pane: 0,
                                target,
                                yaw,
                                pitch,
                                distance,
                            }))
                            .unwrap();
                        if drain {
                            engine.settle_world(std::time::Duration::from_secs(30));
                        } else {
                            engine.poll();
                            if pace_ms > 0 {
                                std::thread::sleep(std::time::Duration::from_millis(pace_ms));
                            }
                        }
                    }
                    drop(engine);
                };
                if spinners > 0 { with_core_spinners(spinners, body) } else { body() }
            });
        });
        snapshot()
    };

    let drain_1 = run_camera_stream(1, 0, true, 0);
    let drain_8 = run_camera_stream(8, 0, true, 0);
    let drain_spin = run_camera_stream(8, 2, true, 0);
    let wd_1 = work_counters(&drain_1, ScriptMode::FlythroughDrain);
    let wd_8 = work_counters(&drain_8, ScriptMode::FlythroughDrain);
    let wd_spin = work_counters(&drain_spin, ScriptMode::FlythroughDrain);
    assert!(wd_1["stream.made"] > 0);
    assert_eq!(wd_1, wd_8, "drained streaming work.* must match at 1 and 8 threads");
    assert_eq!(wd_1, wd_spin, "drained streaming work.* must match under spinner load");

    let async_paced = run_camera_stream(8, 0, false, 12);
    let async_burst = run_camera_stream(1, 2, false, 0);
    assert_eq!(
        work_counters(&async_paced, ScriptMode::FlythroughAsync),
        work_counters(&async_burst, ScriptMode::FlythroughAsync),
        "async work.* counters (engine.commands) stay exact"
    );
    let made_paced = async_paced.counters.iter().find(|c| c.name == "stream.made").map_or(0, |c| c.value);
    let made_burst = async_burst.counters.iter().find(|c| c.name == "stream.made").map_or(0, |c| c.value);
    assert_ne!(
        made_paced, made_burst,
        "PR-P5 control 2: async streaming counter differs across schedules, so declaring it work fails"
    );
    assert_ne!(
        work_counters(&async_paced, ScriptMode::FlythroughDrain),
        work_counters(&async_burst, ScriptMode::FlythroughDrain),
        "misclassifying async run under FlythroughDrain work rules must fail"
    );
}

// ============================================================================
// PR-P6a, PR-P6b, PR-P7 on CPU `town` read + paired controls
// ============================================================================

#[test]
fn pr_p6a_p6b_and_p7_on_town_read_with_controls() {
    let _lock = PROF_SUITE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let town = cav_sim::load("town").expect("load town");

    reset();
    let (town_oct, trees, aim, tower_read) = with_state(State::Detail, || {
        cav_prof::register_thread("main");
        cav_sim::pool::on_threads(8, || {
            let world_spec = town.world.as_ref().unwrap();
            let w = cav_sim::world::World::new(world_spec);
            let octree = cav_sim::world::octree::Octree::build(&w, &|| false).unwrap().unwrap();
            let (trees, aim, read) = run_tower_read_on_octree(&town, &w, &octree, 0, 1e-2);
            (octree, trees, aim, read)
        })
    });
    let snap = snapshot();

    // 1. PR-P6b: clock monotonicity, child-inside-parent, disjoint siblings, duration <= 1 h.
    if let Err(errs) = check_snapshot_clock_and_nesting(&snap) {
        panic!("PR-P6b failed on 8-thread town read:\n{}", errs.join("\n"));
    }
    assert!(
        snap.threads.iter().any(|t| t.starts_with("cav-read-")),
        "worker pool threads registered: {:?}",
        snap.threads
    );

    // 2. PR-P6a (`read.tower`): union of named children's wall >= 90% of `read.tower`.
    let towers = evaluate_tower_attribution(&snap);
    assert_eq!(towers.len(), 1, "expected 1 read.tower record");
    assert!(
        towers[0].share >= ATTRIBUTION_FLOOR,
        "PR-P6a failed on read.tower: share = {:.4} < {:.2} ({:?})",
        towers[0].share,
        ATTRIBUTION_FLOOR,
        towers[0]
    );

    // Control (`PR-P6a` on `read.tower`): muting `read.quadrature` and `read.setup` drops coverage < 90%.
    let readers = cav_sim::read::Readers::new(&town);
    let share = cav_sim::world::work_share(&town);
    reset();
    with_state(State::Spans, || {
        with_muted_callsites(&["read.quadrature", "read.setup"], || {
            cav_sim::pool::on_threads(4, || {
                let _ = cav_sim::world::read_tower(
                    &town_oct,
                    &trees,
                    readers.of(0),
                    &aim,
                    0.0,
                    1e-2,
                    tower_read.cut.clone(),
                    share,
                )
                .unwrap();
            });
        });
    });
    let muted_tower_snap = snapshot();
    let ctrl_towers = evaluate_tower_attribution(&muted_tower_snap);
    assert_eq!(ctrl_towers.len(), 1);
    assert!(
        ctrl_towers[0].share < ATTRIBUTION_FLOOR,
        "PR-P6a control failed: muting read.quadrature + read.setup left share = {:.4} >= 0.90",
        ctrl_towers[0].share
    );
    eprintln!(
        "PR-P6a/P7 town read: read.tower share = {:.4} (muted control = {:.4}), spans = {}",
        towers[0].share,
        ctrl_towers[0].share,
        snap.spans.len()
    );

    // 3. PR-P7: grain rule (`L0`/`L1` p50 >= 20 us, `L2` p50 >= 5 us) on `town` read summary.
    if let Err(violations) = check_grain_rule(&snap) {
        panic!("PR-P7 grain rule failed on town read:\n{}", violations.join("\n"));
    }

    // Control (`PR-P7`): a span planted inside the tight inner cube-kernel loop (< 5 us) MUST fail!
    reset();
    with_state(State::Detail, || {
        let mut acc = 0.0;
        for i in 0..512u32 {
            cav_prof::span!(L1, "ctrl.planted_kernel_inner_span", i);
            acc += cav_core::voxel::kernel::series_difference(
                50.0,
                0.5,
                [20.0 + f64::from(i) * 0.01, -8.0],
                1.5,
                2.0,
                -0.5,
                8,
            );
        }
        black_box(acc);
    });
    let bad_grain_snap = snapshot();
    let grain_errs = check_grain_rule(&bad_grain_snap)
        .expect_err("PR-P7 control must flag a span planted inside the inner kernel loop");
    assert!(grain_errs.iter().any(|e| e.contains("ctrl.planted_kernel_inner_span")), "{grain_errs:?}");

    // Control (`PR-P6b`): out-of-order guard drop flagged.
    reset();
    with_state(State::Spans, || {
        let outer = enter_manual_span_for_test(Level::L1, "ctrl.outer");
        let inner = enter_manual_span_for_test(Level::L1, "ctrl.inner");
        drop(outer);
        drop(inner);
    });
    assert!(check_snapshot_clock_and_nesting(&snapshot()).is_err());
}

// ============================================================================
// GPU exit tests (compiled in `quick`, executed by coordinator on GTX 1660 SUPER)
// ============================================================================

#[test]
fn gpu_pr_p1_town_render_pixels_identical_across_prof_states() {
    let _lock = PROF_SUITE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);
    let gpu = cav_gpu::Gpu::new().expect("GPU adapter");
    let renderer = cav_render::Renderer::new(&gpu);
    let size = [640, 360];

    let render_once = |prof_state: State, threads: usize| -> Vec<u8> {
        reset();
        with_state(prof_state, || {
            cav_sim::pool::on_threads(threads, || {
                let mut engine = cav_engine::Engine::new();
                engine.hold_workers(true);
                engine.set_background_streaming(false);
                let spec = cav_sim::load("town").unwrap();
                engine.apply(cav_engine::Command::load(spec)).unwrap();
                engine.settle_world(std::time::Duration::from_secs(120));
                let frame = engine.frame(0).unwrap();
                renderer.render_rgba(&gpu, frame, size).unwrap()
            })
        })
    };

    let baseline = render_once(State::Off, 1);
    for threads in [1usize, 8] {
        for st in [State::Off, State::Counters, State::Spans, State::Detail] {
            if threads == 1 && st == State::Off {
                continue;
            }
            let got = render_once(st, threads);
            assert_eq!(got, baseline, "PR-P1 GPU pixel mismatch on town at state={st:?}, threads={threads}");
        }
    }

    // Control: shifting the camera by 0.5 m produces distinct rendered pixels.
    let mut ctrl_engine = cav_engine::Engine::new();
    ctrl_engine.hold_workers(true);
    ctrl_engine.set_background_streaming(false);
    ctrl_engine.apply(cav_engine::Command::load(cav_sim::load("town").unwrap())).unwrap();
    let mut t = ctrl_engine.view(0).target;
    t[0] += 0.5;
    ctrl_engine
        .apply(cav_engine::Command::View(cav_engine::ViewCommand::Pan { pane: 0, target: t }))
        .unwrap();
    ctrl_engine.settle_world(std::time::Duration::from_secs(120));
    let ctrl_rgba = renderer.render_rgba(&gpu, ctrl_engine.frame(0).unwrap(), size).unwrap();
    assert_ne!(ctrl_rgba, baseline, "PR-P1 GPU control must detect changed scene view");
}

#[test]
fn gpu_pr_p5_flythrough_drain_is_exact_and_async_draw_calls_differ() {
    let _lock = PROF_SUITE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);

    // 1. `flythrough --drain` at CAV_THREADS=1, 8, and 8 + 2 core spinners: `work.*` identical!
    let run_drained = |threads: usize, spinners: usize| {
        reset();
        with_state(State::Counters, || {
            cav_sim::pool::on_threads(threads, || {
                let body = || {
                    bench::flythrough_with_options(
                        "town",
                        16,
                        [640, 360],
                        30.0,
                        None,
                        2_000.0,
                        ReadMode::Off,
                        FlythroughOptions { drain: true, reset_prof_after_load: true, on_loaded: None },
                    )
                    .expect("drained town flythrough");
                };
                if spinners > 0 { with_core_spinners(spinners, body) } else { body() }
            });
        });
        snapshot()
    };

    let d1 = run_drained(1, 0);
    let d8 = run_drained(8, 0);
    let dspin = run_drained(8, 2);
    let wd1 = work_counters(&d1, ScriptMode::FlythroughDrain);
    let wd8 = work_counters(&d8, ScriptMode::FlythroughDrain);
    let wdspin = work_counters(&dspin, ScriptMode::FlythroughDrain);
    assert!(wd1["gpu.draw_calls"] > 0 && wd1["gpu.bytes_uploaded"] > 0);
    assert_eq!(wd1, wd8, "PR-P5 flythrough --drain work.* differed between 1 and 8 threads");
    assert_eq!(wd1, wdspin, "PR-P5 flythrough --drain work.* differed under 2 spinner threads");

    // 2. Asynchronous `flythrough` across uncontended 8-thread vs spinner-loaded 1-thread schedules:
    // GPU upload/item counters (`gpu.bytes_uploaded`, `gpu.chunks_drawn`) race background
    // makers/meshers and differ across loads (`state` in `FlythroughAsync`, `work` in `FlythroughDrain`).
    let run_async = |threads: usize, spinners: usize| {
        reset();
        with_state(State::Counters, || {
            cav_sim::pool::on_threads(threads, || {
                let body = || {
                    bench::flythrough_with_options(
                        "town",
                        60,
                        [640, 360],
                        90.0,
                        None,
                        2_000.0,
                        ReadMode::Off,
                        FlythroughOptions { drain: false, reset_prof_after_load: true, on_loaded: None },
                    )
                    .expect("async town flythrough");
                };
                if spinners > 0 { with_core_spinners(spinners, body) } else { body() }
            });
        });
        snapshot()
    };

    let a_fast = run_async(8, 0);
    let a_loaded = run_async(1, 2);
    assert_eq!(
        work_counters(&a_fast, ScriptMode::FlythroughAsync),
        work_counters(&a_loaded, ScriptMode::FlythroughAsync),
        "async flythrough work.* counters must stay identical across loads"
    );
    let val = |s: &cav_prof::Snapshot, name: &str| {
        s.counters.iter().find(|c| c.name == name).map_or(0, |c| c.value)
    };
    assert!(
        val(&a_fast, "gpu.bytes_uploaded") != val(&a_loaded, "gpu.bytes_uploaded")
            || val(&a_fast, "gpu.chunks_drawn") != val(&a_loaded, "gpu.chunks_drawn")
            || val(&a_fast, "gpu.draw_calls") != val(&a_loaded, "gpu.draw_calls"),
        "PR-P5 async flythrough gpu.* counters must differ across loads (control that state.* class is needed)"
    );
    // Control: re-declaring draw/upload counters `work` (i.e. using FlythroughDrain rules on async) fails.
    assert_ne!(
        work_counters(&a_fast, ScriptMode::FlythroughDrain),
        work_counters(&a_loaded, ScriptMode::FlythroughDrain)
    );
}

#[test]
fn gpu_pr_p6a_and_p7_town_flythrough_attribution_and_grain_rule() {
    let _lock = PROF_SUITE_LOCK.lock().unwrap_or_else(PoisonError::into_inner);

    // 1. Baseline `town` flythrough (`read` off) under `State::Spans`:
    reset();
    with_state(State::Spans, || {
        bench::flythrough_with_options(
            "town",
            90,
            [1280, 720],
            15.0,
            None,
            1_000.0,
            ReadMode::Off,
            FlythroughOptions { drain: false, reset_prof_after_load: true, on_loaded: None },
        )
        .expect("town flythrough");
    });
    let snap = snapshot();

    // PR-P6b: clock and nesting invariants across all threads & frames.
    if let Err(errs) = check_snapshot_clock_and_nesting(&snap) {
        panic!("PR-P6b failed on town flythrough:\n{}", errs.join("\n"));
    }

    // PR-P7: grain rule on `State::Spans` (`L0`/`L1` p50 >= 20 us).
    if let Err(errs) = check_grain_rule(&snap) {
        panic!("PR-P7 failed on town flythrough (Spans):\n{}", errs.join("\n"));
    }

    // PR-P6a: median over frames of sum(direct L1 under frame) / frame >= 90%.
    let rep = evaluate_frame_l1_attribution(&snap);
    assert_eq!(rep.frame_count, 90);
    assert!(
        rep.median_share >= ATTRIBUTION_FLOOR,
        "PR-P6a town flythrough attribution {:.4} < {:.2}: {rep:?}",
        rep.median_share,
        ATTRIBUTION_FLOOR
    );
    let (top1, top2, top_share) = rep.top_two_l1.expect("at least 2 L1 spans under frame");
    assert!(
        top_share >= TOP_TWO_SELF_SHARE_FLOOR,
        "top two L1 spans ({top1}, {top2}) self-time share {top_share:.4} < 0.15"
    );

    // Control (`PR-P6a`): removing/muting the two hottest L1 spans drops attribution below 90%.
    reset();
    with_state(State::Spans, || {
        with_muted_callsites(&[top1, top2], || {
            bench::flythrough_with_options(
                "town",
                30,
                [1280, 720],
                15.0,
                None,
                1_000.0,
                ReadMode::Off,
                FlythroughOptions { drain: false, reset_prof_after_load: true, on_loaded: None },
            )
            .expect("muted town flythrough");
        });
    });
    let muted_snap = snapshot();
    let ctrl_rep = evaluate_frame_l1_attribution(&muted_snap);
    assert!(
        ctrl_rep.median_share < ATTRIBUTION_FLOOR,
        "PR-P6a control failed: omitting ({top1}, {top2}) left median_share = {:.4} >= 0.90",
        ctrl_rep.median_share
    );

    // 2. `State::Detail` pass (`--detail`) on `town` flythrough exercises L2 `chunk.mesh` and
    // `stream.make` spans and checks `L2 p50 >= 5 us` (`PR-P7`).
    reset();
    with_state(State::Detail, || {
        bench::flythrough_with_options(
            "town",
            45,
            [1280, 720],
            60.0,
            None,
            1_000.0,
            ReadMode::Off,
            FlythroughOptions { drain: false, reset_prof_after_load: true, on_loaded: None },
        )
        .expect("detail town flythrough");
    });
    let detail_snap = snapshot();
    if let Err(errs) = check_grain_rule(&detail_snap) {
        panic!("PR-P7 failed on town flythrough (Detail):\n{}", errs.join("\n"));
    }
}
