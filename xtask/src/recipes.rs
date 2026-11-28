//! The recipes in `docs/extending/` are held to the code: every file, function, test and
//! validation case a recipe names in backticks must exist, so a rename fails `quick` until the
//! recipe follows it.
//!
//! What counts as a name (anything else in backticks is prose or an example and is not checked):
//! - a path under `crates/`, `scenes/`, `docs/`, `xtask/`, `oracle/`, `plan/` or `python/`: the file
//!   exists;
//! - `name()`: a function `fn name` is declared somewhere in the source;
//! - `Type::member` (a path whose last-but-one segment starts with a capital): `member` is
//!   written inside an `impl`, `enum`, `struct` or `trait` block of `Type`, so a method, a
//!   constant or a variant that some other type has does not count (S2's review, finding 32:
//!   the plot recipe named a constant that only another enum had);
//! - `a::tests::b` (a path through modules): the last segment is a word of the source (the Rust,
//!   and the Python under `python/`);
//! - a snake-case word with two or more underscores (a test's name), or an upper-case constant
//!   with an underscore: a word of the source;
//! - `subsystem.case_name`: a validation case's name, quoted in the source;
//! - `name!`: a macro, `macro_rules! name` in the source;
//! - `Type { a, b, c }`: a struct literal, which must name every field of `struct Type` and no
//!   other (with `..` in it, the fields it names must be the struct's), so that a field added
//!   to the struct fails the recipe that builds one by hand (S5's review, I6).
//!
//! And a recipe that has a kind of thing implement a trait names every method of the trait
//! ([`IMPLEMENTED`]): a method added, or a recipe that describes methods the trait does not have
//! and leaves out the ones it does, fails.
//!
//! A recipe may mark a made-up example with `my` or `your` in it (`validation_my_case`,
//! `YourKind`): those are not checked.

use std::path::Path;

/// The names a recipe's text makes, as `(kind, name)`; see the module's rules.
fn named(text: &str) -> Vec<(Kind, String)> {
    let mut out = Vec::new();
    let mut fenced = false;
    for line in text.lines() {
        if line.trim_start().starts_with("```") {
            fenced = !fenced;
            continue;
        }
        if fenced {
            continue;
        }
        for (index, token) in line.split('`').enumerate() {
            // Odd pieces are inside backticks.
            if index % 2 == 0 || token.is_empty() {
                continue;
            }
            let lower = token.to_lowercase();
            if lower.contains("my") || lower.contains("your") || token.contains('<') || token.contains('…')
            {
                continue;
            }
            // Struct literals anywhere in it, as a whole or inside a call.
            let literals = struct_literals(token);
            if !literals.is_empty() {
                out.extend(literals.into_iter().map(|l| (Kind::Literal, l)));
                continue;
            }
            if let Some(name) = token.strip_suffix('!')
                && !name.is_empty()
                && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            {
                out.push((Kind::Macro, name.to_owned()));
                continue;
            }
            let word =
                |text: &str| !text.is_empty() && text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
            let roots = ["crates/", "scenes/", "docs/", "xtask/", "oracle/", "plan/", "python/"];
            if roots.iter().any(|root| token.starts_with(root)) {
                if !token.contains('*') && !token.contains(' ') {
                    out.push((Kind::File, token.trim_end_matches('/').to_owned()));
                }
            } else if let Some(name) = token.strip_suffix("()") {
                let name = name.rsplit("::").next().unwrap_or(name);
                if word(name) {
                    out.push((Kind::Function, name.to_owned()));
                }
            } else if token.contains("::") {
                let last = token.rsplit("::").next().unwrap_or(token);
                let last = last.split('(').next().unwrap_or(last);
                if word(last) && token.split("::").all(|part| word(part.split('(').next().unwrap_or(part))) {
                    let owner = token.rsplit("::").nth(1).unwrap_or("");
                    if owner.starts_with(|c: char| c.is_ascii_uppercase()) {
                        out.push((Kind::Member, format!("{owner}::{last}")));
                    } else {
                        out.push((Kind::Word, last.to_owned()));
                    }
                }
            } else if word(token) {
                let underscores = token.matches('_').count();
                let constant =
                    token.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_');
                let snake = token.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
                if (snake && underscores >= 2) || (constant && underscores >= 1) {
                    out.push((Kind::Word, token.to_owned()));
                }
            } else if let Some((subsystem, case)) = token.split_once('.') {
                let lower = |text: &str| word(text) && !text.chars().any(|c| c.is_ascii_uppercase());
                if lower(subsystem) && lower(case) && case.contains('_') {
                    out.push((Kind::Case, token.to_owned()));
                }
            }
        }
    }
    out
}

/// What kind of thing a recipe names, which decides how it is looked for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    File,
    Function,
    Word,
    Member,
    Case,
    Macro,
    Literal,
}

/// The recipes that have a kind of thing implement a trait, and the traits: every method of
/// each must be named in the recipe, bare or as `Trait::method`.
pub const IMPLEMENTED: &[(&str, &[&str])] = &[("a-shape.md", &["Shape", "Clip", "CellClip", "Stateless"])];

/// Every `Type { a, b, .. }` in a backticked token, alone or inside a call, as `"Type a b .."`: a
/// capitalised name, then braces holding field names (and `..`) separated by commas.
fn struct_literals(token: &str) -> Vec<String> {
    let word = |t: &str| !t.is_empty() && t.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    let mut out = Vec::new();
    for (at, _) in token.match_indices(" { ") {
        let before = &token[..at];
        let name =
            &before[before.rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '_')).map_or(0, |i| i + 1)..];
        let Some(end) = token[at + 3..].find(" }") else { continue };
        let fields: Vec<&str> = token[at + 3..at + 3 + end].split(',').map(str::trim).collect();
        let fields_ok =
            fields.iter().all(|f| *f == ".." || (word(f) && f.starts_with(|c: char| c.is_ascii_lowercase())));
        // An enum's variant (`Kind::Mesh { hash }`) is not a struct's literal.
        let variant = before[..before.len() - name.len()].ends_with("::");
        if word(name) && name.starts_with(|c: char| c.is_ascii_uppercase()) && fields_ok && !variant {
            out.push(format!("{name} {}", fields.join(" ")));
        }
    }
    out
}

/// The block (between its braces) of the first `kind name` declared in `source` (`struct`,
/// `trait`), or `None`.
fn block_of<'a>(source: &'a str, kind: &str, name: &str) -> Option<&'a str> {
    let edge = |c: Option<char>| c.is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
    let header = format!("{kind} {name}");
    for (at, _) in source.match_indices(&header) {
        if !(edge(source[..at].chars().next_back()) && edge(source[at + header.len()..].chars().next())) {
            continue;
        }
        let Some(open) = source[at..].find(['{', ';', '(']).map(|o| at + o) else { continue };
        if source.as_bytes()[open] != b'{' {
            continue;
        }
        let mut depth = 0usize;
        for (offset, byte) in source.as_bytes()[open..].iter().enumerate() {
            match byte {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(&source[open + 1..open + offset]);
                    }
                }
                _ => {}
            }
        }
    }
    None
}

/// The items at the top level of a block: the text with every nested `{ … }` taken out.
fn top_level(block: &str) -> String {
    let mut depth = 0usize;
    let mut out = String::new();
    for c in block.chars() {
        match c {
            '{' => depth += 1,
            '}' => depth = depth.saturating_sub(1),
            _ if depth == 0 => out.push(c),
            _ => {}
        }
    }
    out
}

/// The named fields of `struct name` in `source`, or `None` when there is no such struct.
fn fields_of(source: &str, name: &str) -> Option<Vec<String>> {
    let block = top_level(block_of(source, "struct", name)?);
    let fields = block
        .lines()
        .map(str::trim)
        .filter(|l| !l.starts_with("//") && !l.starts_with('#'))
        .filter_map(|l| {
            let l = l.strip_prefix("pub(crate) ").or_else(|| l.strip_prefix("pub ")).unwrap_or(l);
            let (field, _) = l.split_once(':')?;
            field.chars().all(|c| c.is_ascii_alphanumeric() || c == '_').then(|| field.to_owned())
        })
        .collect();
    Some(fields)
}

/// The methods (`fn name`) declared at the top level of `trait name` in `source`.
fn methods_of(source: &str, name: &str) -> Vec<String> {
    let Some(block) = block_of(source, "trait", name) else { return Vec::new() };
    top_level(block)
        .split("fn ")
        .skip(1)
        .filter_map(|rest| {
            let end = rest.find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))?;
            Some(rest[..end].to_owned())
        })
        .collect()
}

/// The methods of each trait in `traits` (as `Trait::method`) that `recipe` does not name, bare
/// (`` `m` ``, `` `m(…)` ``) or with its trait; a trait not in `source` is named as not found.
fn unnamed_methods(source: &str, recipe: &str, traits: &[&str]) -> Vec<String> {
    let mut out = Vec::new();
    for t in traits {
        let methods = methods_of(source, t);
        if methods.is_empty() {
            out.push(format!("trait `{t}` (not found)"));
        }
        for m in methods {
            let named = [format!("`{m}`"), format!("`{m}("), format!("{t}::{m}`"), format!("{t}::{m}(")];
            if !named.iter().any(|n| recipe.contains(n.as_str())) {
                out.push(format!("{t}::{m}"));
            }
        }
    }
    out
}

/// Whether `member` is written inside a block that declares or implements `owner`: the braces
/// after a header (`impl … owner …`, `enum owner`, `struct owner`, `trait owner`).
fn has_member(source: &str, owner: &str, member: &str) -> bool {
    let edge = |c: Option<char>| c.is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
    for (at, _) in source.match_indices(owner) {
        if !(edge(source[..at].chars().next_back()) && edge(source[at + owner.len()..].chars().next())) {
            continue;
        }
        // The header runs from the end of whatever came before to the block's opening brace.
        let start = source[..at].rfind(['}', ';', '{']).map_or(0, |end| end + 1);
        let header = &source[start..at];
        if !["impl", "enum", "struct", "trait"].iter().any(|keyword| has_word(header, keyword)) {
            continue;
        }
        let Some(open) = source[at..].find(['{', ';']).map(|offset| at + offset) else { continue };
        if source.as_bytes()[open] != b'{' {
            continue;
        }
        let mut depth = 0usize;
        let mut end = source.len();
        for (offset, byte) in source.as_bytes()[open..].iter().enumerate() {
            match byte {
                b'{' => depth += 1,
                b'}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = open + offset;
                        break;
                    }
                }
                _ => {}
            }
        }
        if has_word(&source[open..end], member) {
            return true;
        }
    }
    false
}

/// Whether `name` is in `source` as a whole word.
fn has_word(source: &str, name: &str) -> bool {
    let edge = |c: Option<char>| c.is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
    source.match_indices(name).any(|(at, _)| {
        edge(source[..at].chars().next_back()) && edge(source[at + name.len()..].chars().next())
    })
}

/// The names of `recipe` that are not in the repository at `root` with source text `source`.
fn missing(root: &Path, source: &str, recipe: &str) -> Vec<String> {
    named(recipe)
        .into_iter()
        .filter(|(kind, name)| match kind {
            Kind::File => !root.join(name).exists(),
            Kind::Function => !has_word(source, &format!("fn {name}")),
            Kind::Word => !has_word(source, name),
            Kind::Member => {
                let (owner, member) = name.split_once("::").unwrap_or((name.as_str(), ""));
                !has_member(source, owner, member)
            }
            Kind::Case => !source.contains(&format!("\"{name}\"")),
            Kind::Macro => !has_word(source, &format!("macro_rules! {name}")),
            Kind::Literal => {
                let mut words = name.split(' ');
                let owner = words.next().unwrap_or("");
                let named: Vec<&str> = words.collect();
                let open = named.contains(&"..");
                fields_of(source, owner).is_none_or(|fields| {
                    let listed: Vec<&str> = named.iter().copied().filter(|f| *f != "..").collect();
                    listed.iter().any(|f| !fields.iter().any(|g| g == f))
                        || (!open && fields.iter().any(|g| !listed.contains(&g.as_str())))
                })
            }
        })
        .map(|(kind, name)| format!("{kind:?} `{name}`"))
        .collect()
}

/// Every `.rs` and `.py` file under `dir`, read into one text. The tree is the repository's own
/// source.
fn source_under(dir: &Path, into: &mut String) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        if path.is_dir() {
            if name != "target" && name != ".git" {
                source_under(&path, into);
            }
        } else if path.extension().is_some_and(|ext| ext == "rs" || ext == "py")
            && let Ok(text) = std::fs::read_to_string(&path)
        {
            into.push_str(&text);
            into.push('\n');
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_recipes_name_things_that_exist() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let mut source = String::new();
        for dir in ["crates", "xtask/src", "oracle/tests", "oracle/src", "python"] {
            source_under(&root.join(dir), &mut source);
        }
        // This file's own examples must not be what satisfies a recipe.
        let own = std::fs::read_to_string(root.join("xtask/src/recipes.rs")).unwrap();
        let source = source.replace(&own, "fn the_recipes_name_things_that_exist() {}\n");
        let dir = root.join("docs").join("extending");
        let mut recipes = 0;
        let mut names = 0;
        for entry in std::fs::read_dir(&dir).unwrap().flatten() {
            let path = entry.path();
            if path.extension().is_none_or(|ext| ext != "md") {
                continue;
            }
            let text = std::fs::read_to_string(&path).unwrap();
            let lost = missing(root, &source, &text);
            assert!(lost.is_empty(), "{} names what is not in the code: {lost:?}", path.display());
            for (recipe, traits) in IMPLEMENTED {
                if entry.file_name() == *recipe {
                    let unnamed = unnamed_methods(&source, &text, traits);
                    assert!(unnamed.is_empty(), "{} leaves out the methods {unnamed:?}", path.display());
                }
            }
            recipes += 1;
            names += named(&text).len();
            // Every recipe but the index names an example to read.
            if entry.file_name() != "README.md" {
                assert!(text.contains("**Example to read:**"), "{} names no example", path.display());
            }
        }
        // The index and a recipe for each of the six kinds; and the check is not empty.
        assert!(recipes >= 7, "{recipes} recipes");
        assert!(names >= 100, "only {names} names were checked");

        // Controls: each kind of name, wrong, is found; right, is not.
        let wrong = "Run `no_such_test_at_all`, call `nowhere_fn()`, read `crates/cav-core/src/absent.rs`, \
                     see `Engine::not_a_method`, `FigureKind::starter`, case `timing.no_such_case`, `NOT_A_CONSTANT`, \
                     `python/tests/absent.py` and `test_no_such_python_test`.";
        assert_eq!(missing(root, &source, wrong).len(), 9, "{:?}", missing(root, &source, wrong));
        let right = "Run `the_recipes_name_things_that_exist`? No: `every_documented_command_parses`, call \
                     `sources()`, read `crates/cav-core/src/forward.rs`, see `Engine::prepare`, case \
                     `timing.offset_shifts_one_tower`, `S2_SCENES`, `python/tests/synthetic.py` and \
                     `test_the_redraw_is_the_same_figure`.";
        assert_eq!(missing(root, &source, right), Vec::<String>::new());
        // A member is its own type's: a constant another enum has, a variant of another enum
        // and a method of another type are each not it.
        let two = "pub enum One { A, B }\nimpl One {\n    pub const ALL: [Self; 2] = [Self::A, Self::B];\n}\n\
                   pub enum Two { C }\nimpl Two {\n    pub fn name(self) -> &'static str { if true { \"c\" } else { \"\" } }\n}\n\
                   impl std::fmt::Display for Two { fn fmt(&self) {} }\n";
        assert!(
            has_member(two, "One", "ALL") && has_member(two, "One", "B") && has_member(two, "Two", "name")
        );
        assert!(has_member(two, "Two", "fmt"), "a trait's method implemented for the type is the type's");
        assert!(
            !has_member(two, "Two", "ALL") && !has_member(two, "One", "name") && !has_member(two, "Two", "A")
        );
        assert_eq!(missing(root, two, "`Two::ALL` and `One::ALL`"), ["Member `Two::ALL`"]);
        // A word inside a longer word is not that word.
        assert!(has_word("fn key(", "key") && !has_word("fn monkey(", "key") && !has_word("keyed", "key"));
        // A struct literal names every field (S5's review, I6: a-voxel-body.md built a
        // `ShapeSpec` without the `representation` S5 added); with `..`, the fields it names.
        let fields = "pub struct Spec {\n    /// A.\n    pub kind: Kind,\n    pub pitch: f64,\n    nested: Inner,\n}\n";
        assert_eq!(fields_of(fields, "Spec"), Some(vec!["kind".into(), "pitch".into(), "nested".into()]));
        assert!(missing(root, fields, "`Spec { kind, pitch, nested }`, `Spec { kind, .. }`").is_empty());
        assert_eq!(
            missing(root, fields, "`Spec { kind, pitch }`, `Spec { kind, colour, .. }`, `Absent { a }`"),
            ["Literal `Spec kind pitch`", "Literal `Spec kind colour ..`", "Literal `Absent a`"]
        );
        // The recipe's own old line: the literal inside a call is found.
        assert_eq!(
            missing(
                root,
                &source,
                "`BodySpec::shaped(label, mass, ShapeSpec { kind, pitch, supersample }, motion)`"
            ),
            ["Literal `ShapeSpec kind pitch supersample`"]
        );
        // A macro is one; a trait's methods are each named (S5's review, I6: a-shape.md gave
        // `Clip` methods it does not have and never named `prepare`).
        assert_eq!(
            missing(root, &source, "`stateless_clip!` and `no_such_macro!`"),
            ["Macro `no_such_macro`"]
        );
        let traits = "pub trait Clip: Sync {\n    fn prepare(&self) -> u8;\n}\npub trait Other { fn a(&self) {} fn b(&self); }\n";
        assert_eq!(methods_of(traits, "Other"), ["a", "b"]);
        assert_eq!(unnamed_methods(traits, "give it `work` and `clip`", &["Clip"]), ["Clip::prepare"]);
        assert!(
            unnamed_methods(traits, "its `Clip::prepare` and `a`, `b(x)`", &["Clip", "Other"]).is_empty()
        );
        // Made-up examples and code blocks are not checked.
        assert!(
            named("`validation_my_case`, `YourKind::field`\n```\n`not_checked_in_a_block`\n```").is_empty()
        );
    }
}
