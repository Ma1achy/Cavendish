//! One span's tree: the span as it ran in one frame, with its children, their source lines and
//! the counters of its group. Small by design (an agent's context is the scarce thing): at most
//! [`MAX_SPAN_NODES`] nodes, and it says when it stopped there.
//!
//! The children of a span are the spans the same thread opened inside it (nesting by the
//! records' `depth` and their interval) and the spans a worker adopted from it
//! (`cav_prof::context` / `adopt`, the snapshot's cross-thread edges), each with its own children.

use cav_prof::{Snapshot, SpanRecord};
use serde_json::{Value, json};

use crate::{MAX_SPAN_NODES, ms};

/// One node of a tree.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    /// The span's name.
    pub name: &'static str,
    /// Its source file.
    pub file: &'static str,
    /// Its source line.
    pub line: u32,
    /// The thread it ran on.
    pub thread: String,
    /// Its start, nanoseconds after the tree's root started (negative never: children start inside).
    pub start_ns: u64,
    /// Its duration, nanoseconds.
    pub duration_ns: u64,
    /// Its duration less its same-thread children's.
    pub self_ns: u64,
    /// The `u32` arguments it was opened with (what `docs/profile/spans.md` says they are).
    pub args: [u32; 2],
    /// Depth in this tree, 0 for the root.
    pub depth: usize,
}

/// A span's tree.
#[derive(Clone, Debug, PartialEq)]
pub struct Tree {
    /// The frame of the ring it was taken from, `None` for a recording that bracketed none.
    pub frame: Option<u64>,
    /// The frame's duration, nanoseconds.
    pub frame_ns: Option<u64>,
    /// The nodes, the root first, depth first.
    pub nodes: Vec<Node>,
    /// How many nodes the whole tree has, at least (more than `nodes` when it was cut, and then a
    /// count of what the root's interval holds, not a walk).
    pub total_nodes: usize,
    /// The counters of the span's group (its name up to the first `.`), whole run, `(name, value)`.
    pub counters: Vec<(&'static str, u64)>,
}

struct Context<'a> {
    snapshot: &'a Snapshot,
    records: &'a [SpanRecord],
}

impl Context<'_> {
    fn name(&self, r: &SpanRecord) -> &'static str {
        self.snapshot.callsites.get(r.callsite as usize).map_or("?", |c| c.name)
    }

    /// The children of `parent`, in start order.
    fn children(&self, parent: &SpanRecord) -> Vec<&SpanRecord> {
        let end = parent.start_ns + parent.duration_ns;
        let mut out: Vec<&SpanRecord> = self
            .records
            .iter()
            .filter(|r| {
                r.thread == parent.thread
                    && r.depth == parent.depth + 1
                    && r.start_ns >= parent.start_ns
                    && r.start_ns + r.duration_ns <= end
            })
            .collect();
        // Roots a worker adopted from this span.
        for edge in &self.snapshot.cross_thread {
            if edge.parent_callsite == parent.callsite
                && edge.parent_thread == parent.thread
                && edge.parent_start_ns == parent.start_ns
                && let Some(child) = self.records.iter().find(|r| {
                    r.callsite == edge.child_callsite
                        && r.thread == edge.child_thread
                        && r.start_ns == edge.child_start_ns
                })
            {
                out.push(child);
            }
        }
        out.sort_by_key(|r| (r.start_ns, r.thread));
        out
    }
}

/// The tree of the span `name` in frame `frame` of the ring, or, with none given, in the slowest
/// frame that holds it. With no frames recorded, the longest instance of it in the run.
///
/// # Errors
/// No such span in the recording (with the nearest names), or the frame is not in the ring
/// (with the frames it has).
pub fn tree(snapshot: &Snapshot, name: &str, frame: Option<u64>) -> Result<Tree, String> {
    let ids: Vec<u32> = snapshot
        .callsites
        .iter()
        .enumerate()
        .filter(|(_, c)| c.name == name)
        .map(|(i, _)| i as u32)
        .collect();
    if ids.is_empty() {
        let prefix = name.split('.').next().unwrap_or(name);
        let mut near: Vec<&str> =
            snapshot.spans.iter().map(|s| s.meta.name).filter(|n| n.starts_with(prefix)).collect();
        near.sort_unstable();
        near.dedup();
        near.truncate(8);
        return Err(format!(
            "`{name}` is not a span of this recording{}",
            if near.is_empty() {
                " (it recorded none by that group; `profile summary` lists what it has)".to_owned()
            } else {
                format!("; try {}", near.join(", "))
            }
        ));
    }
    let (records, chosen): (&[SpanRecord], Option<(u64, u64)>) = match frame {
        Some(wanted) => {
            let f = snapshot.frames.iter().find(|f| f.index == wanted).ok_or_else(|| {
                let (first, last) =
                    (snapshot.frames.first().map(|f| f.index), snapshot.frames.last().map(|f| f.index));
                format!("frame {wanted} is not in the ring (it holds {first:?} to {last:?})")
            })?;
            (&f.spans, Some((f.index, f.duration_ns)))
        }
        None if !snapshot.frames.is_empty() => {
            let f = snapshot
                .frames
                .iter()
                .filter(|f| f.spans.iter().any(|r| ids.contains(&r.callsite)))
                .max_by_key(|f| f.duration_ns)
                .ok_or_else(|| {
                    format!("`{name}` ran in no frame of the ring{}", dropped_note(snapshot, None))
                })?;
            (&f.spans, Some((f.index, f.duration_ns)))
        }
        None => (&snapshot.records, None),
    };
    let root =
        records.iter().filter(|r| ids.contains(&r.callsite)).max_by_key(|r| r.duration_ns).ok_or_else(
            || {
                format!(
                    "`{name}` did not run in frame {}{}",
                    chosen.map_or(0, |c| c.0),
                    dropped_note(snapshot, chosen.map(|c| c.0))
                )
            },
        )?;
    let cx = Context { snapshot, records };
    let mut nodes = Vec::new();
    let mut total = 0usize;
    let mut stopped = false;
    walk(&cx, root, root.start_ns, 0, &mut nodes, &mut total, &mut stopped);
    if stopped {
        // Not walked past the cap (each node's children cost a scan): the total is then the
        // records the root's interval holds on its thread, at least what was visited.
        let end = root.start_ns + root.duration_ns;
        let inside = records
            .iter()
            .filter(|r| {
                r.thread == root.thread && r.start_ns >= root.start_ns && r.start_ns + r.duration_ns <= end
            })
            .count();
        total = total.max(inside);
    }
    let group = name.split('.').next().unwrap_or(name);
    let counters = snapshot
        .counters
        .iter()
        .filter(|c| c.name.split('.').next() == Some(group))
        .map(|c| (c.name, c.value))
        .collect();
    Ok(Tree {
        frame: chosen.map(|c| c.0),
        frame_ns: chosen.map(|c| c.1),
        nodes,
        total_nodes: total,
        counters,
    })
}

/// What to add when a span is missing: a frame past the per-frame span cap drops the spans that
/// close last, and a root closes last.
fn dropped_note(snapshot: &Snapshot, frame: Option<u64>) -> String {
    let dropped: u64 =
        snapshot.frames.iter().filter(|f| frame.is_none_or(|i| f.index == i)).map(|f| f.dropped_spans).sum();
    if dropped == 0 {
        String::new()
    } else {
        format!(
            "; the ring dropped {dropped} spans of {} (a frame keeps at most 16384, and the span that closes last, a root, is the one lost)",
            if frame.is_some() { "that frame" } else { "its frames" }
        )
    }
}

fn walk(
    cx: &Context<'_>,
    record: &SpanRecord,
    origin: u64,
    depth: usize,
    out: &mut Vec<Node>,
    total: &mut usize,
    stopped: &mut bool,
) {
    *total += 1;
    if out.len() >= MAX_SPAN_NODES {
        *stopped = true;
        return;
    }
    let children = cx.children(record);
    let same_thread: u64 = children.iter().filter(|c| c.thread == record.thread).map(|c| c.duration_ns).sum();
    if out.len() < MAX_SPAN_NODES {
        let meta = cx.snapshot.callsites.get(record.callsite as usize);
        out.push(Node {
            name: cx.name(record),
            file: meta.map_or("?", |m| m.file),
            line: meta.map_or(0, |m| m.line),
            thread: cx
                .snapshot
                .threads
                .get(usize::from(record.thread))
                .cloned()
                .unwrap_or_else(|| format!("thread {}", record.thread)),
            start_ns: record.start_ns.saturating_sub(origin),
            duration_ns: record.duration_ns,
            self_ns: record.duration_ns.saturating_sub(same_thread),
            args: record.args,
            depth,
        });
    }
    for child in children {
        walk(cx, child, origin, depth + 1, out, total, stopped);
    }
}

impl Tree {
    /// Whether the tree was cut at [`MAX_SPAN_NODES`].
    #[must_use]
    pub fn cut(&self) -> bool {
        self.total_nodes > self.nodes.len()
    }

    /// The tree as JSON: `nodes` flat in depth-first order with each node's `depth`, so that a
    /// cap drops the deepest, latest ones first; the cut is stated.
    #[must_use]
    pub fn to_json(&self) -> Value {
        json!({
            "schema": cav_engine::debug::SCHEMA,
            "what": "span-tree",
            "root": self.nodes.first().map(|n| n.name),
            "frame": self.frame,
            "frame_ms": self.frame_ns.map(ms),
            "nodes_total": self.total_nodes,
            "nodes_shown": self.nodes.len(),
            "node_cap": MAX_SPAN_NODES,
            "cut_at_node_cap": self.cut(),
            "children_flat": self.nodes.iter().map(|n| json!({
                "depth": n.depth, "name": n.name, "file": n.file, "line": n.line, "thread": n.thread,
                "start_ns": n.start_ns, "duration_ns": n.duration_ns, "self_ns": n.self_ns, "args": n.args,
            })).collect::<Vec<_>>(),
            "counters_of_group_whole_run": self.counters.iter().map(|(name, value)| json!({"name": name, "value": value})).collect::<Vec<_>>(),
        })
    }

    /// The tree as indented text.
    #[must_use]
    pub fn to_text(&self) -> String {
        let mut lines = vec![format!(
            "{} in {}: {} of {} nodes{}",
            self.nodes.first().map_or("?", |n| n.name),
            self.frame.map_or("the run (no frame bracketed)".to_owned(), |f| format!(
                "frame {f} ({:.2} ms)",
                ms(self.frame_ns.unwrap_or(0))
            )),
            self.nodes.len(),
            self.total_nodes,
            if self.cut() { format!(" (cut at the {MAX_SPAN_NODES}-node cap)") } else { String::new() },
        )];
        for n in &self.nodes {
            lines.push(format!(
                "{}{} {:.3} ms (self {:.3}) [{}] {}:{}",
                "  ".repeat(n.depth),
                n.name,
                ms(n.duration_ns),
                ms(n.self_ns),
                n.thread,
                n.file,
                n.line
            ));
        }
        if !self.counters.is_empty() {
            let list: Vec<String> = self.counters.iter().map(|(n, v)| format!("{n}={v}")).collect();
            lines.push(format!("counters of the group, whole run: {}", list.join(" ")));
        }
        lines.join("\n")
    }
}
