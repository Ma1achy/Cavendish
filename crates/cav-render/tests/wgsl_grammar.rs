//! Every shipped WGSL module held to the WGSL specification's expression grammar (the second
//! interim review of S25, I1).
//!
//! naga, which compiles the shaders natively and in every gpu test, parses `a ^ b * c` with C's
//! precedence. The specification does not: a bitwise operator's operands are unary expressions,
//! so `a ^ b * c` is not WGSL, and Chrome and Edge (Tint) refuse the module. The page then draws
//! nothing. This check holds every `.wgsl` file under `crates/*/src` to the grammar's rules on
//! mixing binary operators (WGSL §8.19, "Operator precedence and associativity"):
//!
//! - `&`, `|` and `^` take unary operands: one bitwise operator, and no other binary operator, in
//!   an expression without parentheses (`a & b & c`, never `a & b | c`, `a ^ b * c`, `a & b == c`);
//! - `<<` and `>>` take unary operands and do not chain (`a << b`, never `a << b + c`);
//! - a relational operator joins two shift expressions and does not chain (never `a < b < c`);
//! - `&&` and `||` are not mixed without parentheses.
//!
//! Template lists (`vec3<f32>`, `array<vec4<u32>>`) are told from `<` and `>` by the
//! specification's own template-list discovery (WGSL §3.9). The check is a lint on the text, not a
//! parser: what it does not judge (types, names, everything else Tint checks) is the web tier's
//! (`scripts/wgsl_tint.mjs`, which compiles each module in headless Chrome).

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The byte offsets of every `<` and `>` that opens or closes a template list, by the
/// specification's template-list discovery algorithm (WGSL §3.9), on the text with its comments
/// blanked.
fn template_brackets(text: &[u8]) -> BTreeSet<usize> {
    let mut found = BTreeSet::new();
    // (offset of the `<`, nesting depth at it)
    let mut pending: Vec<(usize, usize)> = Vec::new();
    let mut depth = 0usize;
    let mut at = 0usize;
    let ident_start = |c: u8| c.is_ascii_alphabetic() || c == b'_';
    let ident_part = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    while at < text.len() {
        let c = text[at];
        if c.is_ascii_whitespace() {
            at += 1;
        } else if ident_start(c) {
            while at < text.len() && ident_part(text[at]) {
                at += 1;
            }
            while at < text.len() && text[at].is_ascii_whitespace() {
                at += 1;
            }
            if text.get(at) == Some(&b'<') {
                pending.push((at, depth));
                at += 1;
                if matches!(text.get(at), Some(b'<') | Some(b'=')) {
                    pending.pop();
                    at += 1;
                }
            }
        } else if c.is_ascii_digit() {
            // A number, its suffix and exponent included (`1e-3`, `0x1Fu`), so that `e3` is not
            // read as a name followed by `<`.
            at += 1;
            while at < text.len() && (ident_part(text[at]) || text[at] == b'.') {
                let exponent = matches!(text[at], b'e' | b'E' | b'p' | b'P');
                at += 1;
                if exponent && matches!(text.get(at), Some(b'+') | Some(b'-')) {
                    at += 1;
                }
            }
        } else if c == b'>' {
            if let Some(&(open, d)) = pending.last()
                && d == depth
            {
                pending.pop();
                found.insert(open);
                found.insert(at);
            }
            at += 1;
        } else if c == b'(' || c == b'[' {
            depth += 1;
            at += 1;
        } else if c == b')' || c == b']' {
            while pending.last().is_some_and(|&(_, d)| d >= depth) {
                pending.pop();
            }
            depth = depth.saturating_sub(1);
            at += 1;
        } else if c == b'!' {
            at += if text.get(at + 1) == Some(&b'=') { 2 } else { 1 };
        } else if c == b'=' {
            if text.get(at + 1) == Some(&b'=') {
                at += 2;
            } else {
                depth = 0;
                pending.clear();
                at += 1;
            }
        } else if c == b';' || c == b'{' || c == b':' {
            depth = 0;
            pending.clear();
            at += 1;
        } else if (c == b'&' && text.get(at + 1) == Some(&b'&'))
            || (c == b'|' && text.get(at + 1) == Some(&b'|'))
        {
            while pending.last().is_some_and(|&(_, d)| d >= depth) {
                pending.pop();
            }
            at += 2;
        } else {
            at += 1;
        }
    }
    found
}

/// The text with every comment replaced by spaces (newlines kept), so that offsets and line
/// numbers stay those of the file. Block comments nest, as in WGSL.
fn blank_comments(text: &str) -> Vec<u8> {
    let mut out = text.as_bytes().to_vec();
    let mut at = 0;
    while at < out.len() {
        if out[at..].starts_with(b"//") {
            while at < out.len() && out[at] != b'\n' {
                out[at] = b' ';
                at += 1;
            }
        } else if out[at..].starts_with(b"/*") {
            let mut nested = 0usize;
            while at < out.len() {
                if out[at..].starts_with(b"/*") {
                    nested += 1;
                    out[at] = b' ';
                    out[at + 1] = b' ';
                    at += 2;
                } else if out[at..].starts_with(b"*/") {
                    nested -= 1;
                    out[at] = b' ';
                    out[at + 1] = b' ';
                    at += 2;
                    if nested == 0 {
                        break;
                    }
                } else {
                    if out[at] != b'\n' {
                        out[at] = b' ';
                    }
                    at += 1;
                }
            }
        } else {
            at += 1;
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Token<'a> {
    /// A name or a literal: something an expression can end with.
    Operand,
    /// A keyword that starts a statement or a declaration (`return`, `let`, `if`, ...).
    Keyword,
    /// Punctuation or an operator, as written.
    Punct(&'a str),
    /// A template list's `<` or `>`.
    TemplateOpen,
    TemplateClose,
}

const KEYWORDS: [&str; 22] = [
    "alias",
    "break",
    "case",
    "const",
    "const_assert",
    "continue",
    "continuing",
    "default",
    "diagnostic",
    "discard",
    "else",
    "enable",
    "fn",
    "for",
    "if",
    "let",
    "loop",
    "override",
    "requires",
    "return",
    "struct",
    "switch",
];
const MORE_KEYWORDS: [&str; 2] = ["var", "while"];

/// The longest operators first, so that `<<=` is one token.
const PUNCTUATION: [&str; 31] = [
    "<<=", ">>=", "->", "&&", "||", "==", "!=", "<=", ">=", "<<", ">>", "+=", "-=", "*=", "/=", "%=", "&=",
    "|=", "^=", "++", "--", "+", "-", "*", "/", "%", "&", "|", "^", "<", ">",
];

/// The tokens of a blanked text, each with its line (from 1).
fn tokens(text: &[u8]) -> Vec<(Token<'_>, usize)> {
    let templates = template_brackets(text);
    let mut out = Vec::new();
    let mut line = 1;
    let mut at = 0;
    while at < text.len() {
        let c = text[at];
        if c == b'\n' {
            line += 1;
            at += 1;
        } else if c.is_ascii_whitespace() {
            at += 1;
        } else if c.is_ascii_alphabetic() || c == b'_' {
            let start = at;
            while at < text.len() && (text[at].is_ascii_alphanumeric() || text[at] == b'_') {
                at += 1;
            }
            let word = std::str::from_utf8(&text[start..at]).unwrap_or("");
            let keyword = KEYWORDS.contains(&word) || MORE_KEYWORDS.contains(&word);
            out.push((if keyword { Token::Keyword } else { Token::Operand }, line));
        } else if c.is_ascii_digit() || (c == b'.' && text.get(at + 1).is_some_and(u8::is_ascii_digit)) {
            at += 1;
            while at < text.len()
                && (text[at].is_ascii_alphanumeric() || text[at] == b'_' || text[at] == b'.')
            {
                let exponent = matches!(text[at], b'e' | b'E' | b'p' | b'P');
                at += 1;
                if exponent && matches!(text.get(at), Some(b'+') | Some(b'-')) {
                    at += 1;
                }
            }
            out.push((Token::Operand, line));
        } else if templates.contains(&at) {
            out.push((if c == b'<' { Token::TemplateOpen } else { Token::TemplateClose }, line));
            at += 1;
        } else {
            let rest = &text[at..];
            let op = PUNCTUATION.iter().find(|p| rest.starts_with(p.as_bytes()));
            let len = op.map_or(1, |p| p.len());
            let s = std::str::from_utf8(&text[at..at + len]).unwrap_or("?");
            out.push((Token::Punct(s), line));
            at += len;
        }
    }
    out
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Class {
    Bitwise,
    Shift,
    Relational,
    Logical,
    Arithmetic,
}

fn class(op: &str) -> Option<Class> {
    Some(match op {
        "&" | "|" | "^" => Class::Bitwise,
        "<<" | ">>" => Class::Shift,
        "==" | "!=" | "<" | ">" | "<=" | ">=" => Class::Relational,
        "&&" | "||" => Class::Logical,
        "+" | "-" | "*" | "/" | "%" => Class::Arithmetic,
        _ => return None,
    })
}

/// Why a sequence of binary operators at one level of parentheses is not a WGSL expression, or
/// `None` if it is one.
fn judge(ops: &[&str]) -> Option<String> {
    if ops.is_empty() {
        return None;
    }
    if ops.iter().any(|op| class(op) == Some(Class::Bitwise)) {
        let first = ops[0];
        if ops.iter().any(|op| *op != first) || class(first) != Some(Class::Bitwise) {
            return Some(format!(
                "`{}` mixed without parentheses (a bitwise operator's operands are unary)",
                ops.join(" ")
            ));
        }
        return None;
    }
    let logical: Vec<&&str> = ops.iter().filter(|op| class(op) == Some(Class::Logical)).collect();
    if logical.iter().any(|op| **op != *logical[0]) {
        return Some(format!("`&&` and `||` mixed without parentheses in `{}`", ops.join(" ")));
    }
    for relational in ops.split(|op| class(op) == Some(Class::Logical)) {
        let compares = relational.iter().filter(|op| class(op) == Some(Class::Relational)).count();
        if compares > 1 {
            return Some(format!("comparisons chained in `{}`", ops.join(" ")));
        }
        for shift in relational.split(|op| class(op) == Some(Class::Relational)) {
            if shift.iter().any(|op| class(op) == Some(Class::Shift)) && shift.len() > 1 {
                return Some(format!("a shift's operand not unary in `{}`", ops.join(" ")));
            }
        }
    }
    None
}

/// Every expression in `source` whose binary operators the grammar does not allow together, as
/// `(line, why)`.
fn violations(source: &str) -> Vec<(usize, String)> {
    let blanked = blank_comments(source);
    let tokens = tokens(&blanked);
    let mut found = Vec::new();
    // One list of binary operators for each open level: (, [, a template list, and the top.
    let mut levels: Vec<(Vec<&str>, usize)> = vec![(Vec::new(), 1)];
    let close = |levels: &mut Vec<(Vec<&str>, usize)>, found: &mut Vec<(usize, String)>| {
        if let Some((ops, line)) = levels.last_mut() {
            if let Some(why) = judge(ops) {
                found.push((*line, why));
            }
            ops.clear();
        }
    };
    let mut previous: Option<Token> = None;
    for &(token, line) in &tokens {
        let operand_before =
            matches!(previous, Some(Token::Operand) | Some(Token::Punct(")")) | Some(Token::Punct("]")));
        match token {
            Token::Punct("(") | Token::Punct("[") | Token::TemplateOpen => levels.push((Vec::new(), line)),
            Token::Punct(")") | Token::Punct("]") | Token::TemplateClose => {
                close(&mut levels, &mut found);
                if levels.len() > 1 {
                    levels.pop();
                }
            }
            Token::Punct(op) if class(op).is_some() && operand_before => {
                if let Some((ops, at)) = levels.last_mut() {
                    if ops.is_empty() {
                        *at = line;
                    }
                    ops.push(op);
                }
            }
            Token::Punct(op) if class(op).is_some() => {} // unary: `-x`, `&v`, `*p`
            Token::Operand | Token::Punct(".") | Token::Punct("!") | Token::Punct("~") => {}
            // Anything else ends the expression at this level: `,`, `;`, `{`, `}`, `:`, `=`, the
            // compound assignments, `->`, `++`, a keyword.
            _ => close(&mut levels, &mut found),
        }
        previous = Some(token);
    }
    while !levels.is_empty() {
        close(&mut levels, &mut found);
        levels.pop();
    }
    found
}

/// Every `.wgsl` file under `crates/*/src`, sorted.
fn shipped_modules() -> Vec<PathBuf> {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).join("..");
    let mut out = Vec::new();
    let mut stack: Vec<PathBuf> = std::fs::read_dir(&crates)
        .expect("the crates folder")
        .filter_map(|entry| entry.ok().map(|e| e.path().join("src")))
        .filter(|p| p.is_dir())
        .collect();
    while let Some(dir) = stack.pop() {
        for entry in std::fs::read_dir(&dir).expect("a source folder").flatten() {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "wgsl") {
                out.push(path);
            }
        }
    }
    out.sort();
    out
}

#[test]
fn every_shipped_wgsl_module_keeps_the_spec_s_operator_grammar() {
    let modules = shipped_modules();
    // The five modules of the renderer at least; a moved folder must not leave nothing checked.
    assert!(modules.len() >= 5, "found only {modules:?}");
    let mut wrong = Vec::new();
    for path in &modules {
        let source = std::fs::read_to_string(path).expect("a module");
        for (line, why) in violations(&source) {
            wrong.push(format!("{}:{line}: {why}", path.display()));
        }
    }
    assert!(
        wrong.is_empty(),
        "not WGSL by the specification's grammar (Chrome refuses these):\n{}",
        wrong.join("\n")
    );
}

#[test]
fn the_grammar_check_finds_what_tint_refuses() {
    // The control: the line #316 fixed, as it was, is found; and each other rule's planted case.
    let planted = [
        "fn f(a: u32, b: u32, c: u32) -> u32 { return a ^ (b) * c; }",
        "fn f(a: u32, b: u32, c: u32) -> u32 { return a & b | c; }",
        "fn f(a: u32, b: u32) -> bool { return a & b == 0u; }",
        "fn f(a: u32, b: u32, c: u32) -> u32 { return a << b + c; }",
        "fn f(a: u32, b: u32, c: u32) -> u32 { return a + b >> c; }",
        "fn f(a: u32, b: u32, c: u32) -> u32 { return a >> b >> c; }",
        "fn f(a: f32, b: f32, c: f32) -> bool { return a < b == true; }",
        "fn f(a: bool, b: bool, c: bool) -> bool { return a && b || c; }",
        "fn f(a: vec3<u32>) -> u32 { let x = vec3<u32>(1u, 2u, 3u); return x.x ^ a.y * 2u; }",
        "fn f(a: u32) -> u32 { var x = 0u; x = a | 1u + 2u; return x; }",
    ];
    for source in planted {
        assert!(!violations(source).is_empty(), "not found: {source}");
    }
    let world = include_str!("../src/world_render.wgsl").replace(
        "in.brick ^ ((c.x + 32u * (c.y + 32u * c.z)) * 2654435761u)",
        "in.brick ^ (c.x + 32u * (c.y + 32u * c.z)) * 2654435761u",
    );
    assert_ne!(
        world,
        include_str!("../src/world_render.wgsl"),
        "the line #316 fixed has moved; plant it again"
    );
    assert_eq!(violations(&world).len(), 1, "the line #316 fixed, unfixed, is found once");
}

#[test]
fn the_grammar_check_passes_what_the_spec_allows() {
    // The other arm: every rule's allowed neighbours, template lists, unary operators, comments.
    let allowed = [
        "fn f(a: u32, b: u32, c: u32) -> u32 { return a ^ ((b) * c); }",
        "fn f(a: u32, b: u32, c: u32) -> u32 { return a & b & c; }",
        "fn f(a: u32, b: u32) -> bool { return (a & b) == 0u; }",
        "fn f(a: u32, b: u32, c: u32) -> u32 { return a << (b + c); }",
        "fn f(a: u32, b: u32) -> bool { return a >> 1u == b; }",
        "fn f(a: f32, b: f32, c: f32, d: f32) -> bool { return a < b && c > d && a <= d; }",
        "fn f(a: f32, b: f32) -> f32 { return -a * b + a / b - a % b; }",
        "var<storage, read> x: array<vec4<u32>>;",
        "fn f(p: ptr<function, f32>) -> f32 { return *p * 2.0 + vec3<f32>(1.0, 2e-3, 0x1p4).x; }",
        "fn f(a: array<vec2<f32>, 4>) -> f32 { return select(a[0].x, a[1].y, a[2].x < a[3].y); }",
        "fn f(a: u32) -> u32 { var i = 0u; i++; i += a >> 2u; return i; } // a ^ b * c in a comment",
        "/* a ^ b * c /* nested */ still a comment */ fn f(a: u32) -> u32 { return ~a & 1u; }",
    ];
    for source in allowed {
        assert!(violations(source).is_empty(), "{source}: {:?}", violations(source));
    }
}
