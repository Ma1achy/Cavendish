//! Subsystem memory ledger, GPU resource kinds, RON budget table, and `PR-M2a`–`PR-M4` checks
//! (`docs/research/profiler.md` §§3.3, 4.1, 4.3, 11).
//!
//! Kept free of external crate dependencies (`std` only, `#![forbid(unsafe_code)]`) so downstream
//! crates (`cav-sim`, `cav-gpu`, `cav-render`, `cav-plot`, `cav-engine`, `cav-app`) can expose
//! `fn memory(&self, ledger: &mut MemoryLedger)` unconditionally whether or not `cav-prof`'s
//! runtime `prof` feature is enabled.

/// Raw contents of `crates/cav-prof/budgets.ron`.
pub const BUDGETS_RON: &str = include_str!("../budgets.ron");

/// Relative Gate A ceiling (`0.25 %` of cycle-1 live bytes per cycle, `docs/research/profiler.md` §4.3).
pub const LEAK_GATE_A_FRACTION: f64 = 0.0025;

/// Absolute Gate B ceiling (`256 KiB` of unaccounted bytes per cycle, `docs/research/profiler.md` §4.3).
pub const LEAK_GATE_B_BYTES_PER_CYCLE: f64 = 256.0 * 1024.0;

/// Relative tolerance (`10 %`) for `PR-M2b` independent owner honesty checks.
pub const OWNER_HONESTY_MAX_REL_ERROR: f64 = 0.10;

/// Relative tolerance (`10 %`) for `PR-M3` GPU ledger cross-check against `wgpu`'s internal counters.
pub const GPU_CROSS_CHECK_REL_SLACK: f64 = 0.10;

/// Fixed sub-allocator slack (`4 MiB`) for `PR-M3` GPU ledger cross-check against `wgpu`.
pub const GPU_CROSS_CHECK_ABS_SLACK_BYTES: u64 = 4 * 1024 * 1024;

/// Closed set of GPU resource categories (`docs/research/profiler.md` §3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum GpuMemoryKind {
    /// Sparse world brick buffer, brick instance table, and around-camera brick lookup grid (empty
    /// since TASK-S25-48: coarse bricks are quads in the `ChunkMeshes` arena).
    WorldBricks = 0,
    /// Chunk quad vertex arena, chunk origins, draw descriptors, and per-chunk draw ranges.
    ChunkMeshes = 1,
    /// Indirect draw-argument buffers populated by GPU frustum/occlusion cull passes.
    Indirect = 2,
    /// Uniform, camera, palette, and cull-parameter buffers.
    Globals = 3,
    /// Render targets (colour, depth, resolved single-sample depth, and MSAA attachments).
    Targets = 4,
    /// `MAP_READ` buffers used for headless image/buffer readback and timestamp query readback.
    Readback = 5,
    /// Temporary upload staging buffers.
    Staging = 6,
    /// `egui` font/user textures and offscreen UI composite targets.
    Ui = 7,
    /// Miscellaneous dynamic geometry buffers (body meshes, debug lines, wireframe overlays).
    Other = 8,
}

impl GpuMemoryKind {
    /// All nine [`GpuMemoryKind`] variants in canonical index order (`0..9`).
    pub const ALL: [Self; 9] = [
        Self::WorldBricks,
        Self::ChunkMeshes,
        Self::Indirect,
        Self::Globals,
        Self::Targets,
        Self::Readback,
        Self::Staging,
        Self::Ui,
        Self::Other,
    ];

    /// Canonical snake_case identifier used in profiler summaries and JSON reports.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::WorldBricks => "world_bricks",
            Self::ChunkMeshes => "chunk_meshes",
            Self::Indirect => "indirect",
            Self::Globals => "globals",
            Self::Targets => "targets",
            Self::Readback => "readback",
            Self::Staging => "staging",
            Self::Ui => "ui",
            Self::Other => "other",
        }
    }

    /// Index in `0..9` matching [`Self::ALL`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Live and peak GPU byte and object counts for one [`GpuMemoryKind`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuKindReport {
    /// Resource category.
    pub kind: GpuMemoryKind,
    /// Currently resident GPU bytes of this kind.
    pub live_bytes: u64,
    /// High-water GPU bytes observed for this kind since creation or last peak reset.
    pub peak_bytes: u64,
    /// Currently live buffer + texture handles of this kind.
    pub live_count: u64,
}

/// One CPU subsystem's self-reported resident footprint and optional byte cap.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OwnerEntry {
    /// Stable dotted subsystem name (matching `budgets.ron`, e.g. `"streaming"`, `"world_store"`).
    pub name: String,
    /// Resident heap bytes currently held by this owner.
    pub resident_bytes: u64,
    /// Optional byte cap reported directly from the owner's `Caps` / budget field (`PR-M4`).
    pub cap_bytes: Option<u64>,
}

/// Point-in-time memory ledger combining allocator ground truth, CPU subsystem reports, and GPU
/// resource categories (`docs/research/profiler.md` §§3.3, 4.1).
///
/// `unaccounted = allocator_live - sum(owners)` is a *definition* ([`Self::unaccounted_bytes`]),
/// never a tautological identity test.
#[derive(Clone, Debug)]
pub struct MemoryLedger {
    allocator_live_bytes: Option<u64>,
    allocator_peak_bytes: Option<u64>,
    owners: Vec<OwnerEntry>,
    gpu_kinds: [GpuKindReport; 9],
    gpu_total_peak_bytes: u64,
    gpu_bytes_uploaded: u64,
    gpu_buffers_created: u64,
    gpu_textures_created: u64,
}

impl Default for MemoryLedger {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryLedger {
    /// Creates an empty [`MemoryLedger`]; populates allocator live/peak automatically if
    /// `prof-alloc` or [`crate::install_alloc_hooks`] is active.
    #[must_use]
    pub fn new() -> Self {
        let mut ledger = Self::empty();
        if let Some(snap) = crate::allocator_snapshot() {
            ledger.allocator_live_bytes = Some(snap.live_bytes);
            ledger.allocator_peak_bytes = Some(snap.peak_bytes);
        }
        ledger
    }

    /// Creates an empty [`MemoryLedger`] without querying global allocator hooks.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            allocator_live_bytes: None,
            allocator_peak_bytes: None,
            owners: Vec::with_capacity(16),
            gpu_kinds: GpuMemoryKind::ALL.map(|kind| GpuKindReport {
                kind,
                live_bytes: 0,
                peak_bytes: 0,
                live_count: 0,
            }),
            gpu_total_peak_bytes: 0,
            gpu_bytes_uploaded: 0,
            gpu_buffers_created: 0,
            gpu_textures_created: 0,
        }
    }

    /// Sets the counting allocator's live and peak bytes explicitly.
    pub fn set_allocator(&mut self, live_bytes: u64, peak_bytes: u64) {
        self.allocator_live_bytes = Some(live_bytes);
        self.allocator_peak_bytes = Some(peak_bytes);
    }

    /// Allocator live bytes recorded on this ledger (`None` when built without a counting allocator).
    #[must_use]
    pub const fn allocator_live_bytes(&self) -> Option<u64> {
        self.allocator_live_bytes
    }

    /// Allocator peak bytes recorded on this ledger (`None` when built without a counting allocator).
    #[must_use]
    pub const fn allocator_peak_bytes(&self) -> Option<u64> {
        self.allocator_peak_bytes
    }

    /// Records (or accumulates into) a named CPU subsystem's resident byte report and optional cap.
    ///
    /// When multiple independent instances contribute under the same `name` (for example, primary
    /// and comparison `Forward` stores in `Engine::compare`, or `Cache` and `RegionSaver` under
    /// `"region_cache"`), both `resident_bytes` and per-instance `cap_bytes` sum across instances.
    pub fn record(&mut self, name: &str, resident_bytes: u64, cap_bytes: Option<u64>) {
        if let Some(existing) = self.owners.iter_mut().find(|e| e.name == name) {
            existing.resident_bytes = existing.resident_bytes.saturating_add(resident_bytes);
            if let Some(c) = cap_bytes {
                existing.cap_bytes = Some(existing.cap_bytes.unwrap_or(0).saturating_add(c));
            }
            return;
        }
        self.owners.push(OwnerEntry { name: name.to_owned(), resident_bytes, cap_bytes });
    }

    /// Recorded CPU subsystem owner entries in registration order.
    #[must_use]
    pub fn owners(&self) -> &[OwnerEntry] {
        &self.owners
    }

    /// Looks up a CPU subsystem entry by `name`.
    #[must_use]
    pub fn owner(&self, name: &str) -> Option<&OwnerEntry> {
        self.owners.iter().find(|e| e.name == name)
    }

    /// Sum of all recorded CPU owners' `resident_bytes`.
    #[must_use]
    pub fn owners_total_bytes(&self) -> u64 {
        self.owners.iter().fold(0u64, |acc, e| acc.saturating_add(e.resident_bytes))
    }

    /// Definition: `allocator_live - sum(owners)` in signed bytes (`None` if no allocator reading
    /// was supplied).
    #[must_use]
    pub fn unaccounted_bytes_checked(&self) -> Option<i64> {
        let live = self.allocator_live_bytes?;
        Some((live as i128 - self.owners_total_bytes() as i128) as i64)
    }

    /// Definition: `allocator_live - sum(owners)` in signed bytes (`0` minus `owners_total_bytes`
    /// if no allocator reading was supplied).
    #[must_use]
    pub fn unaccounted_bytes(&self) -> i64 {
        let live = self.allocator_live_bytes.unwrap_or(0);
        (live as i128 - self.owners_total_bytes() as i128) as i64
    }

    /// Records live, peak, and handle count for one [`GpuMemoryKind`].
    pub fn record_gpu_kind(
        &mut self,
        kind: GpuMemoryKind,
        live_bytes: u64,
        peak_bytes: u64,
        live_count: u64,
    ) {
        let slot = &mut self.gpu_kinds[kind.index()];
        slot.live_bytes = slot.live_bytes.saturating_add(live_bytes);
        slot.peak_bytes = slot.peak_bytes.saturating_add(peak_bytes);
        slot.live_count = slot.live_count.saturating_add(live_count);
        let live_sum = self.gpu_live_bytes();
        if live_sum > self.gpu_total_peak_bytes {
            self.gpu_total_peak_bytes = live_sum;
        }
    }

    /// Records global GPU ledger totals (true simultaneous peak across kinds, cumulative upload
    /// bytes, and cumulative created buffer/texture counts).
    pub fn record_gpu_totals(
        &mut self,
        total_peak_bytes: u64,
        bytes_uploaded: u64,
        buffers_created: u64,
        textures_created: u64,
    ) {
        self.gpu_total_peak_bytes = self.gpu_total_peak_bytes.max(total_peak_bytes);
        self.gpu_bytes_uploaded = self.gpu_bytes_uploaded.saturating_add(bytes_uploaded);
        self.gpu_buffers_created = self.gpu_buffers_created.saturating_add(buffers_created);
        self.gpu_textures_created = self.gpu_textures_created.saturating_add(textures_created);
    }

    /// Per-kind GPU reports across all nine [`GpuMemoryKind`]s.
    #[must_use]
    pub const fn gpu_kinds(&self) -> &[GpuKindReport; 9] {
        &self.gpu_kinds
    }

    /// GPU report for a specific [`GpuMemoryKind`].
    #[must_use]
    pub const fn gpu_kind(&self, kind: GpuMemoryKind) -> GpuKindReport {
        self.gpu_kinds[kind.index()]
    }

    /// Sum of currently live GPU bytes across all [`GpuMemoryKind`]s.
    #[must_use]
    pub fn gpu_live_bytes(&self) -> u64 {
        self.gpu_kinds.iter().fold(0u64, |acc, k| acc.saturating_add(k.live_bytes))
    }

    /// Simultaneous high-water GPU bytes across all [`GpuMemoryKind`]s.
    #[must_use]
    pub const fn gpu_peak_bytes(&self) -> u64 {
        self.gpu_total_peak_bytes
    }

    /// Sum of currently live GPU buffer + texture handles across all [`GpuMemoryKind`]s.
    #[must_use]
    pub fn gpu_live_count(&self) -> u64 {
        self.gpu_kinds.iter().fold(0u64, |acc, k| acc.saturating_add(k.live_count))
    }

    /// Cumulative bytes uploaded to the GPU (`write_buffer`, `create_buffer_init`, `write_texture`).
    #[must_use]
    pub const fn gpu_bytes_uploaded(&self) -> u64 {
        self.gpu_bytes_uploaded
    }

    /// Cumulative tracked GPU buffers created on the device.
    #[must_use]
    pub const fn gpu_buffers_created(&self) -> u64 {
        self.gpu_buffers_created
    }

    /// Cumulative tracked GPU textures created on the device.
    #[must_use]
    pub const fn gpu_textures_created(&self) -> u64 {
        self.gpu_textures_created
    }
}

// ============================================================================
// `budgets.ron` table and `PR-M4` single-source-of-truth budget evaluation
// ============================================================================

/// Where a budget row's byte ceiling comes from (`PR-M4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CapSpec {
    /// Read the cap directly from the owner's `MemoryLedger` entry (`Caps` is the single source).
    Owner,
    /// Fixed byte ceiling specified in `budgets.ron` for subsystems without an in-struct `Caps`.
    Fixed(u64),
}

/// One row of `budgets.ron`.
#[derive(Clone, Debug, PartialEq)]
pub struct BudgetEntry {
    /// Subsystem name (`"streaming"`, `"world_store"`, `"ui.textures"`, `"gpu.total"`, …).
    pub name: String,
    /// Source of the subsystem's byte ceiling.
    pub cap: CapSpec,
    /// Fraction of `cap` in `(0.0, 1.0]` at which [`BudgetState::Warn`] triggers.
    pub warn_fraction: f64,
}

/// Health state of one subsystem against its effective byte cap.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BudgetState {
    /// Owner has no byte cap (`CapSpec::Owner` and the owner reported `cap_bytes: None`).
    Unbounded,
    /// Resident bytes are strictly below `warn_fraction * cap` and at most `cap`.
    Ok,
    /// Resident bytes reached `warn_fraction * cap` without exceeding `cap`.
    Warn,
    /// Resident bytes strictly exceed `cap`.
    Over,
}

/// Evaluated budget row combining [`MemoryLedger`] usage with [`BudgetTable`] policy.
#[derive(Clone, Debug, PartialEq)]
pub struct BudgetStatus {
    /// Subsystem name.
    pub name: String,
    /// Current resident bytes (`gpu_live_bytes` for `"gpu.total"`).
    pub resident_bytes: u64,
    /// Resolved byte ceiling (`None` when unbounded).
    pub cap_bytes: Option<u64>,
    /// Warning threshold fraction in `(0.0, 1.0]`.
    pub warn_fraction: f64,
    /// Usage fraction `resident_bytes / cap_bytes` (`None` when unbounded).
    pub fraction: Option<f64>,
    /// Resulting budget health state.
    pub state: BudgetState,
}

/// Parsed budget table loaded from `crates/cav-prof/budgets.ron`.
#[derive(Clone, Debug, PartialEq)]
pub struct BudgetTable {
    entries: Vec<BudgetEntry>,
}

impl BudgetTable {
    /// Parses the compiled-in `crates/cav-prof/budgets.ron` table.
    #[must_use]
    pub fn builtin() -> Self {
        Self::parse_ron(BUDGETS_RON).expect("compiled-in crates/cav-prof/budgets.ron must parse")
    }

    /// Rows in declaration order.
    #[must_use]
    pub fn entries(&self) -> &[BudgetEntry] {
        &self.entries
    }

    /// Returns a copy with `name`'s cap forced to `CapSpec::Fixed(cap_bytes)` (used by `PR-M4`
    /// control arms and CLI/test overrides).
    #[must_use]
    pub fn with_cap_override(&self, name: &str, cap_bytes: u64) -> Self {
        let mut clone = self.clone();
        if let Some(row) = clone.entries.iter_mut().find(|e| e.name == name) {
            row.cap = CapSpec::Fixed(cap_bytes);
        } else {
            clone.entries.push(BudgetEntry {
                name: name.to_owned(),
                cap: CapSpec::Fixed(cap_bytes),
                warn_fraction: 0.85,
            });
        }
        clone
    }

    /// Evaluates every row in this table (plus any extra capped owners present in `ledger`)
    /// against `ledger`.
    #[must_use]
    pub fn check(&self, ledger: &MemoryLedger) -> Vec<BudgetStatus> {
        let mut out = Vec::with_capacity(self.entries.len() + 4);
        for row in &self.entries {
            let (resident_bytes, owner_cap) = if row.name == "gpu.total" {
                (ledger.gpu_live_bytes(), None)
            } else if row.name == "ui.textures" {
                (ledger.gpu_kind(GpuMemoryKind::Ui).live_bytes, None)
            } else if let Some(entry) = ledger.owner(&row.name) {
                (entry.resident_bytes, entry.cap_bytes)
            } else {
                (0, None)
            };
            let cap_bytes = match row.cap {
                CapSpec::Owner => owner_cap,
                CapSpec::Fixed(c) => Some(c),
            };
            out.push(eval_budget_row(&row.name, resident_bytes, cap_bytes, row.warn_fraction));
        }
        for extra in ledger.owners() {
            if !self.entries.iter().any(|r| r.name == extra.name) {
                out.push(eval_budget_row(&extra.name, extra.resident_bytes, extra.cap_bytes, 0.85));
            }
        }
        out
    }

    /// Minimal `std`-only RON parser for `budgets.ron` (`entries: [ (name: "...", cap: ..., warn_fraction: ...), ]`).
    pub fn parse_ron(src: &str) -> Result<Self, String> {
        let stripped: String = src
            .lines()
            .map(|line| match line.find("//") {
                Some(idx) => &line[..idx],
                None => line,
            })
            .collect::<Vec<_>>()
            .join("\n");
        let list_start =
            stripped.find('[').ok_or_else(|| "budgets.ron missing `[` for entries".to_owned())?;
        let list_end = stripped.rfind(']').ok_or_else(|| "budgets.ron missing `]` for entries".to_owned())?;
        if list_end < list_start {
            return Err("budgets.ron `]` precedes `[`".to_owned());
        }
        let body = &stripped[list_start + 1..list_end];
        let mut entries = Vec::new();
        let mut cursor = body;
        while let Some(open) = cursor.find('(') {
            let after_open = &cursor[open + 1..];
            let mut depth = 1usize;
            let mut close_idx = None;
            let mut in_str = false;
            for (i, ch) in after_open.char_indices() {
                if ch == '"' {
                    in_str = !in_str;
                } else if !in_str {
                    if ch == '(' {
                        depth += 1;
                    } else if ch == ')' {
                        depth -= 1;
                        if depth == 0 {
                            close_idx = Some(i);
                            break;
                        }
                    }
                }
            }
            let close = close_idx.ok_or_else(|| "unclosed `(` in budgets.ron entry".to_owned())?;
            let tuple_str = &after_open[..close];
            entries.push(parse_budget_tuple(tuple_str)?);
            cursor = &after_open[close + 1..];
        }
        if entries.is_empty() {
            return Err("budgets.ron contained zero entries".to_owned());
        }
        Ok(Self { entries })
    }
}

fn eval_budget_row(
    name: &str,
    resident_bytes: u64,
    cap_bytes: Option<u64>,
    warn_fraction: f64,
) -> BudgetStatus {
    let (fraction, state) = match cap_bytes {
        None => (None, BudgetState::Unbounded),
        Some(0) => {
            if resident_bytes > 0 {
                (Some(f64::INFINITY), BudgetState::Over)
            } else {
                (Some(0.0), BudgetState::Ok)
            }
        }
        Some(cap) => {
            let frac = (resident_bytes as f64) / (cap as f64);
            let st = if resident_bytes > cap {
                BudgetState::Over
            } else if frac >= warn_fraction {
                BudgetState::Warn
            } else {
                BudgetState::Ok
            };
            (Some(frac), st)
        }
    };
    BudgetStatus { name: name.to_owned(), resident_bytes, cap_bytes, warn_fraction, fraction, state }
}

fn parse_budget_tuple(tuple_str: &str) -> Result<BudgetEntry, String> {
    let mut name: Option<String> = None;
    let mut cap: Option<CapSpec> = None;
    let mut warn_fraction: Option<f64> = None;

    for raw_field in split_top_level_commas(tuple_str) {
        let field = raw_field.trim();
        if field.is_empty() {
            continue;
        }
        let (k, v) = field.split_once(':').ok_or_else(|| format!("expected `key: value` in `{field}`"))?;
        let key = k.trim();
        let val = v.trim();
        match key {
            "name" => {
                let s = val
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .ok_or_else(|| format!("expected quoted string for `name`, got `{val}`"))?;
                name = Some(s.to_owned());
            }
            "cap" => {
                if val == "Owner" {
                    cap = Some(CapSpec::Owner);
                } else if let Some(inner) = val.strip_prefix("Fixed(").and_then(|s| s.strip_suffix(')')) {
                    let clean: String = inner.chars().filter(|&c| c != '_').collect();
                    let n =
                        clean.trim().parse::<u64>().map_err(|e| format!("invalid Fixed cap `{val}`: {e}"))?;
                    cap = Some(CapSpec::Fixed(n));
                } else {
                    return Err(format!("unknown cap spec `{val}`"));
                }
            }
            "warn_fraction" => {
                let f = val.parse::<f64>().map_err(|e| format!("invalid warn_fraction `{val}`: {e}"))?;
                if !(f > 0.0 && f <= 1.0) {
                    return Err(format!("warn_fraction `{f}` must lie in (0, 1]"));
                }
                warn_fraction = Some(f);
            }
            other => return Err(format!("unknown field `{other}` in budgets.ron")),
        }
    }

    Ok(BudgetEntry {
        name: name.ok_or_else(|| "missing `name` in budgets.ron row".to_owned())?,
        cap: cap.ok_or_else(|| "missing `cap` in budgets.ron row".to_owned())?,
        warn_fraction: warn_fraction
            .ok_or_else(|| "missing `warn_fraction` in budgets.ron row".to_owned())?,
    })
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut depth = 0usize;
    let mut in_str = false;
    let mut start = 0usize;
    for (i, ch) in s.char_indices() {
        if ch == '"' {
            in_str = !in_str;
        } else if !in_str {
            match ch {
                '(' | '[' => depth += 1,
                ')' | ']' => depth = depth.saturating_sub(1),
                ',' if depth == 0 => {
                    parts.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
    }
    parts.push(&s[start..]);
    parts
}

// ============================================================================
// `PR-M2b` (owner honesty), `PR-M3` (GPU cross-check), `PR-M2a` (leak cycle)
// ============================================================================

/// Outcome of an independent `PR-M2b` owner honesty check (`|reported - actual| / actual <= 10 %`).
#[derive(Clone, Debug, PartialEq)]
pub struct OwnerHonestyCheck {
    /// Subsystem name under test.
    pub name: String,
    /// Net live heap delta measured by the counting allocator when constructing the owner alone.
    pub allocator_bytes: u64,
    /// Bytes self-reported by `owner.memory(&mut ledger)`.
    pub reported_bytes: u64,
    /// Absolute difference `|reported_bytes - allocator_bytes|`.
    pub abs_diff_bytes: u64,
    /// Relative error `abs_diff_bytes / max(allocator_bytes, 1)`.
    pub rel_error: f64,
    /// Whether `rel_error <= 0.10` (`PR-M2b`).
    pub passed: bool,
}

/// Evaluates `PR-M2b` for one subsystem built in isolation under the counting allocator.
#[must_use]
pub fn check_owner_honesty(name: &str, allocator_bytes: u64, reported_bytes: u64) -> OwnerHonestyCheck {
    let abs_diff_bytes = reported_bytes.abs_diff(allocator_bytes);
    let denom = allocator_bytes.max(1) as f64;
    let rel_error = (abs_diff_bytes as f64) / denom;
    OwnerHonestyCheck {
        name: name.to_owned(),
        allocator_bytes,
        reported_bytes,
        abs_diff_bytes,
        rel_error,
        passed: rel_error <= OWNER_HONESTY_MAX_REL_ERROR,
    }
}

/// Outcome of `PR-M3` cross-checking the GPU ledger against `wgpu`'s internal memory counters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GpuCrossCheck {
    /// Total live GPU bytes reported by Cavendish's `GpuLedger`.
    pub ledger_live_bytes: u64,
    /// Total live buffer + texture bytes reported by `wgpu`'s internal HAL counters.
    pub backend_bytes: u64,
    /// Absolute difference `|ledger_live_bytes - backend_bytes|`.
    pub abs_diff_bytes: u64,
    /// Allowed sub-allocator slack (`10 % of backend_bytes + 4 MiB`).
    pub allowed_slack_bytes: u64,
    /// Whether `abs_diff_bytes <= allowed_slack_bytes` (`PR-M3`).
    pub passed: bool,
}

/// Evaluates `PR-M3` (`|ledger - backend| <= 10 % * backend + 4 MiB`).
#[must_use]
pub fn check_gpu_ledger_vs_backend(ledger_live_bytes: u64, backend_bytes: u64) -> GpuCrossCheck {
    let abs_diff_bytes = ledger_live_bytes.abs_diff(backend_bytes);
    let rel_slack = ((backend_bytes as f64) * GPU_CROSS_CHECK_REL_SLACK) as u64;
    let allowed_slack_bytes = rel_slack.saturating_add(GPU_CROSS_CHECK_ABS_SLACK_BYTES);
    GpuCrossCheck {
        ledger_live_bytes,
        backend_bytes,
        abs_diff_bytes,
        allowed_slack_bytes,
        passed: abs_diff_bytes <= allowed_slack_bytes,
    }
}

/// Quiescent post-cycle memory measurement for one iteration `k` (`1..=8`) of `PR-M2a`
/// (`docs/research/profiler.md` §4.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeakCycleSample {
    /// 1-based cycle index (`1..=8`).
    pub cycle: usize,
    /// Counting allocator live bytes at the quiescent post-cycle checkpoint.
    pub live_bytes: u64,
    /// Unaccounted bytes (`live_bytes - owners_total_bytes`) at the quiescent checkpoint.
    pub unaccounted_bytes: i64,
    /// Per-kind GPU `(live_bytes, live_count)` at the quiescent checkpoint.
    pub gpu_by_kind: [(u64, u64); 9],
}

impl LeakCycleSample {
    /// Captures a [`LeakCycleSample`] from `cycle` (`1..=8`), `live_bytes` (e.g. steady-state
    /// quiescent live heap), and a populated `ledger`.
    #[must_use]
    pub fn from_ledger(cycle: usize, live_bytes: u64, ledger: &MemoryLedger) -> Self {
        let mut ledger_with_live = ledger.clone();
        ledger_with_live.set_allocator(live_bytes, ledger.allocator_peak_bytes().unwrap_or(live_bytes));
        let gpu_by_kind = ledger_with_live.gpu_kinds().map(|k| (k.live_bytes, k.live_count));
        Self { cycle, live_bytes, unaccounted_bytes: ledger_with_live.unaccounted_bytes(), gpu_by_kind }
    }
}

/// Evaluated 8-cycle leak detector report (`docs/research/profiler.md` §4.3, `PR-M2a`).
#[derive(Clone, Debug, PartialEq)]
pub struct LeakReport {
    /// Cycle-1 reference live heap bytes (`live_1`) used to scale Gate A and the planted leak.
    pub cycle_1_live_bytes: u64,
    /// Ordinary least-squares slope of `live_bytes` over cycles `3..=8` (`bytes / cycle`).
    pub live_slope_bytes_per_cycle: f64,
    /// Gate A ceiling (`0.25 % * cycle_1_live_bytes` per cycle).
    pub gate_a_limit_bytes_per_cycle: f64,
    /// Whether `live_slope_bytes_per_cycle <= gate_a_limit_bytes_per_cycle`.
    pub gate_a_passed: bool,
    /// Ordinary least-squares slope of `unaccounted_bytes` over cycles `3..=8` (`bytes / cycle`).
    pub unaccounted_slope_bytes_per_cycle: f64,
    /// Gate B ceiling (`256 KiB` per cycle).
    pub gate_b_limit_bytes_per_cycle: f64,
    /// Whether `unaccounted_slope_bytes_per_cycle <= gate_b_limit_bytes_per_cycle`.
    pub gate_b_passed: bool,
    /// Whether per-kind GPU `(live_bytes, live_count)` at cycle 8 equals cycle 3's exactly.
    pub gpu_exact_passed: bool,
    /// Overall `PR-M2a` verdict (`gate_a_passed && gate_b_passed && gpu_exact_passed`).
    pub passed: bool,
}

/// Planted per-cycle leak size mandated by `docs/research/profiler.md` §4.3:
/// `max(3 * 0.0025 * live_1, 768 KiB)` bytes per cycle, guaranteed to trip BOTH Gate A and Gate B.
#[must_use]
pub fn planted_leak_bytes_per_cycle(cycle_1_live_bytes: u64) -> usize {
    let three_gate_a = ((cycle_1_live_bytes as f64) * (3.0 * LEAK_GATE_A_FRACTION)).ceil() as usize;
    let three_gate_b = 768 * 1024;
    three_gate_a.max(three_gate_b)
}

/// Non-tripping control leak size mandated by `docs/research/profiler.md` §4.3:
/// one third of Gate B (`256 KiB / 3 ≈ 85 KiB` per cycle).
#[must_use]
pub const fn sub_threshold_leak_bytes_per_cycle() -> usize {
    (256 * 1024) / 3
}

/// Evaluates `PR-M2a` over 8 neutral cycles (`samples.len() == 8`), discarding warm-up cycles 1–2
/// and fitting ordinary least-squares slopes across cycles `3..=8`.
///
/// `reference_live_1` is the cycle-1 resident scene heap (`live_1` in `docs/research/profiler.md`
/// §4.3: e.g. peak/active resident bytes of cycle 1 for load/unload cycles, or quiescent resident
/// bytes after cycle 1 for edit/undo cycles on a loaded scene).
#[must_use]
pub fn evaluate_leak_cycles(samples: &[LeakCycleSample], reference_live_1: u64) -> LeakReport {
    assert!(
        samples.len() >= 8,
        "PR-M2a requires at least 8 cycles (discarding 1..=2, fitting 3..=8); got {}",
        samples.len()
    );
    let tail = &samples[2..8];
    let live_ys: Vec<f64> = tail.iter().map(|s| s.live_bytes as f64).collect();
    let unacc_ys: Vec<f64> = tail.iter().map(|s| s.unaccounted_bytes as f64).collect();
    let live_slope = ols_slope_unit_step(&live_ys);
    let unacc_slope = ols_slope_unit_step(&unacc_ys);

    let gate_a_limit = (reference_live_1 as f64) * LEAK_GATE_A_FRACTION;
    let gate_b_limit = LEAK_GATE_B_BYTES_PER_CYCLE;
    let gate_a_passed = live_slope <= gate_a_limit;
    let gate_b_passed = unacc_slope <= gate_b_limit;
    let gpu_exact_passed = samples[7].gpu_by_kind == samples[2].gpu_by_kind;

    LeakReport {
        cycle_1_live_bytes: reference_live_1,
        live_slope_bytes_per_cycle: live_slope,
        gate_a_limit_bytes_per_cycle: gate_a_limit,
        gate_a_passed,
        unaccounted_slope_bytes_per_cycle: unacc_slope,
        gate_b_limit_bytes_per_cycle: gate_b_limit,
        gate_b_passed,
        gpu_exact_passed,
        passed: gate_a_passed && gate_b_passed && gpu_exact_passed,
    }
}

/// Ordinary least-squares slope `cov(x, y) / var(x)` for equally spaced unit-step `x = 0, 1, …, n-1`.
#[must_use]
pub fn ols_slope_unit_step(ys: &[f64]) -> f64 {
    let n = ys.len();
    if n < 2 {
        return 0.0;
    }
    let mean_x = (n - 1) as f64 * 0.5;
    let mean_y = ys.iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, &y) in ys.iter().enumerate() {
        let dx = (i as f64) - mean_x;
        num += dx * (y - mean_y);
        den += dx * dx;
    }
    if den == 0.0 { 0.0 } else { num / den }
}

// ============================================================================
// Standard collection heap-size estimators (`std::collections::{HashMap, BTreeMap}`)
// ============================================================================

/// Estimates the heap allocation in bytes of a `std::collections::HashMap<K, V>` (`hashbrown`
/// SwissTable: power-of-two `(K, V)` bucket array + 1 control byte per bucket + 16-byte group mirror).
#[must_use]
pub const fn hashmap_heap_bytes<K, V>(capacity: usize) -> usize {
    if capacity == 0 {
        return 0;
    }
    let scaled = capacity.saturating_mul(8);
    let min_buckets = scaled.div_ceil(7);
    let buckets = if min_buckets <= 4 { 4 } else { min_buckets.next_power_of_two() };
    buckets.saturating_mul(size_of::<(K, V)>()).saturating_add(buckets).saturating_add(16)
}

/// Estimates the heap allocation in bytes of a `std::collections::HashSet<T>` (`HashMap<T, ()>`).
#[must_use]
pub const fn hashset_heap_bytes<T>(capacity: usize) -> usize {
    hashmap_heap_bytes::<T, ()>(capacity)
}

/// Estimates the heap allocation in bytes of a `std::collections::BTreeMap<K, V>` (`B = 6`,
/// 11 entries per node, ~8 entries average occupancy).
#[must_use]
pub const fn btreemap_heap_bytes<K, V>(len: usize) -> usize {
    if len == 0 {
        return 0;
    }
    let leaf_nodes = len.div_ceil(8);
    let node_bytes = 36usize.saturating_add(11usize.saturating_mul(size_of::<K>() + size_of::<V>()));
    leaf_nodes.saturating_mul(node_bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_budgets_ron_parses_and_checks_caps_with_one_byte_control() {
        let table = BudgetTable::builtin();
        assert!(table.entries().len() >= 12);
        let streaming_row = table.entries().iter().find(|e| e.name == "streaming").expect("streaming row");
        assert_eq!(streaming_row.cap, CapSpec::Owner);

        let mut ledger = MemoryLedger::empty();
        ledger.set_allocator(100_000, 120_000);
        ledger.record("streaming", 40_000, Some(100_000));
        ledger.record("world_store", 90_000, Some(100_000));
        ledger.record("octree", 12_000, None);

        // Definition: `unaccounted = allocator_live - sum(owners)`.
        assert_eq!(ledger.owners_total_bytes(), 142_000);
        assert_eq!(ledger.unaccounted_bytes(), 100_000 - 142_000);

        let statuses = table.check(&ledger);
        let st_stream = statuses.iter().find(|s| s.name == "streaming").unwrap();
        assert_eq!(st_stream.cap_bytes, Some(100_000));
        assert_eq!(st_stream.state, BudgetState::Ok);

        let st_ws = statuses.iter().find(|s| s.name == "world_store").unwrap();
        assert_eq!(st_ws.state, BudgetState::Warn);

        let st_oct = statuses.iter().find(|s| s.name == "octree").unwrap();
        assert_eq!(st_oct.state, BudgetState::Unbounded);

        // PR-M4 control: overriding `streaming` cap to 1 byte immediately flags `BudgetState::Over`.
        let tight = table.with_cap_override("streaming", 1).check(&ledger);
        let st_tight = tight.iter().find(|s| s.name == "streaming").unwrap();
        assert_eq!(st_tight.cap_bytes, Some(1));
        assert_eq!(st_tight.state, BudgetState::Over);
    }

    #[test]
    fn leak_cycle_ols_discards_warmup_and_checks_both_gates_and_device_kinds() {
        let live_1 = 64 * 1024 * 1024u64; // 64 MiB
        let mut clean = Vec::new();
        for k in 1..=8 {
            // Warm-up jump between cycle 1 and 2 must be ignored when fitting cycles 3..=8.
            let warm = if k == 1 { 0 } else { 2 * 1024 * 1024 };
            let mut gpu = [(0u64, 0u64); 9];
            gpu[GpuMemoryKind::WorldBricks.index()] = (8 * 1024 * 1024, 3);
            clean.push(LeakCycleSample {
                cycle: k,
                live_bytes: live_1 + warm,
                unaccounted_bytes: 512 * 1024,
                gpu_by_kind: gpu,
            });
        }
        let rep = evaluate_leak_cycles(&clean, live_1);
        assert!(rep.passed, "{rep:?}");
        assert_eq!(rep.live_slope_bytes_per_cycle, 0.0);

        // Control 1: planted `max(3 * 0.0025 * live_1, 768 KiB)` per cycle trips BOTH gates.
        let leak_step = planted_leak_bytes_per_cycle(live_1);
        let mut leaking = clean.clone();
        for (i, s) in leaking.iter_mut().enumerate() {
            let extra = ((i + 1) * leak_step) as u64;
            s.live_bytes += extra;
            s.unaccounted_bytes += extra as i64;
        }
        let rep_leak = evaluate_leak_cycles(&leaking, live_1);
        assert!(!rep_leak.gate_a_passed, "Gate A must trip: {rep_leak:?}");
        assert!(!rep_leak.gate_b_passed, "Gate B must trip: {rep_leak:?}");
        assert!(!rep_leak.passed);

        // Control 2: planted `1/3 * Gate B` (`~85 KiB`/cycle) on 64 MiB trips NEITHER gate.
        let sub_step = sub_threshold_leak_bytes_per_cycle();
        let mut sub = clean.clone();
        for (i, s) in sub.iter_mut().enumerate() {
            let extra = ((i + 1) * sub_step) as u64;
            s.live_bytes += extra;
            s.unaccounted_bytes += extra as i64;
        }
        let rep_sub = evaluate_leak_cycles(&sub, live_1);
        assert!(rep_sub.passed, "1/3 Gate B must not trip on >=35 MiB scene: {rep_sub:?}");

        // Control 3: GPU buffer count mismatch at cycle 8 vs cycle 3 fails `gpu_exact_passed`.
        let mut gpu_drift = clean;
        gpu_drift[7].gpu_by_kind[GpuMemoryKind::Globals.index()].1 += 1;
        let rep_gpu = evaluate_leak_cycles(&gpu_drift, live_1);
        assert!(!rep_gpu.gpu_exact_passed);
        assert!(!rep_gpu.passed);
    }

    #[test]
    fn ui_vram_stays_out_of_cpu_unaccounted_and_multi_instance_caps_sum() {
        let table = BudgetTable::builtin();

        // B3(a): `GpuMemoryKind::Ui` VRAM feeds `"ui.textures"` and `"gpu.total"` in `BudgetTable`
        // without polluting CPU `owners_total_bytes` or `unaccounted_bytes`.
        let mut ledger = MemoryLedger::empty();
        ledger.set_allocator(50 << 20, 60 << 20);
        ledger.record("streaming", 42 << 20, Some(64 << 20));
        ledger.record_gpu_kind(GpuMemoryKind::Ui, 80 << 20, 80 << 20, 2);

        assert_eq!(ledger.owners_total_bytes(), 42 << 20, "VRAM must not enter CPU owners_total_bytes");
        assert_eq!(ledger.unaccounted_bytes(), (8 << 20) as i64);

        let statuses = table.check(&ledger);
        let ui_row = statuses.iter().find(|s| s.name == "ui.textures").expect("ui.textures row");
        assert_eq!(ui_row.resident_bytes, 80 << 20);
        assert_eq!(ui_row.state, BudgetState::Over, "80 MiB UI VRAM > 64 MiB cap must flag Over");

        // Control B3(a): mistakenly recording VRAM as a CPU owner subtracts 80 MiB from CPU
        // `unaccounted_bytes`, turning `+8 MiB` into `-72 MiB`.
        let mut polluted = ledger.clone();
        polluted.record("ui.textures", 80 << 20, None);
        assert_eq!(polluted.unaccounted_bytes(), -((72 << 20) as i64));

        // B3(b): two independent capped instances (e.g. `self.forward` + `cmp_fwd` in `Engine::compare`,
        // each at 180 MiB under its own 256 MiB cap) sum both `resident_bytes` (360 MiB) and
        // `cap_bytes` (512 MiB) -> 70.3 % (`BudgetState::Ok`).
        let mut multi = MemoryLedger::empty();
        multi.record("forward", 180 << 20, Some(256 << 20));
        multi.record("forward", 180 << 20, Some(256 << 20));
        let fwd_entry = multi.owner("forward").unwrap();
        assert_eq!(fwd_entry.resident_bytes, 360 << 20);
        assert_eq!(fwd_entry.cap_bytes, Some(512 << 20));
        let st_multi = table.check(&multi);
        let fwd_ok = st_multi.iter().find(|s| s.name == "forward").unwrap();
        assert_eq!(fwd_ok.state, BudgetState::Ok);

        // Control B3(b): overwriting the cap back to a single instance's 256 MiB flags `Over`, and
        // genuinely exceeding the combined 512 MiB cap (290 MiB + 290 MiB = 580 MiB) also flags `Over`.
        let single_cap_ctrl = table.with_cap_override("forward", 256 << 20).check(&multi);
        assert_eq!(single_cap_ctrl.iter().find(|s| s.name == "forward").unwrap().state, BudgetState::Over);

        let mut over_both = MemoryLedger::empty();
        over_both.record("forward", 290 << 20, Some(256 << 20));
        over_both.record("forward", 290 << 20, Some(256 << 20));
        let st_over = table.check(&over_both);
        assert_eq!(st_over.iter().find(|s| s.name == "forward").unwrap().state, BudgetState::Over);
    }
}
