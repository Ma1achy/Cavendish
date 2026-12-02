"""
The mechanical part of the owner's Python style (``.claude/skills/python-style``), checked and,
where it is only spacing, mended.

    python scripts/style_check.py                  check every Python file and snippet in scope
    python scripts/style_check.py --fix            rewrite the spacing the checker can mend
    python scripts/style_check.py --self-test      plant each violation and see it caught
    python scripts/style_check.py path ...         check these files only

What it holds, each by a rule name that the report starts with:

    keyword-space    ``f(a = 1)``, ``def f(a: int = 1)``, ``@dataclass(frozen = True)``: a space
                     either side of the ``=`` of a keyword argument or a default
    banner           ``# ===== TITLE =====`` at the left margin, ``BANNER_WIDTH`` wide, centred
    aligned-columns  the types (and the defaults) of a multi-line signature or of a run of
                     dataclass fields start in one column each
    private-method   a method that is private is ``__name`` (name mangling), never ``_name``
    future-import    ``from __future__ import annotations`` in every module
    module-docstring a module opens with its docstring
    line-length      at most ``LINE_LENGTH`` characters

What it does not hold (a person or pyright does): names, docstring sections, the ``Result`` type,
types. Out of scope are the research records (``docs/research``, ``docs/papers``), ``brand`` and
``reference``: they are left as written.

The files in scope are the ones git tracks: ``*.py`` and the ``python`` fences of ``*.md``.
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

# ======================================= THE RULES ========================================

LINE_LENGTH:  int = 105
"""The longest line, characters (the skill says about 105)."""

BANNER_WIDTH: int = 92
"""A banner's width, characters, with its ``# `` (``# ====== TITLE ======``)."""

EXCLUDED: tuple[str, ...] = ("docs/research/", "docs/papers/", "brand/", "reference/", "target/")
"""The paths, from the repository root, that this checker leaves alone."""

BANNER = re.compile(r"^# =+ \S.*? =+$")
"""What a banner looks like, whatever its width."""


@dataclass(frozen = True)
class Violation:
    """
    One place where the style is not kept.

    Attributes:
        path    (str): The file, as the report shows it.
        line    (int): The line, from 1.
        rule    (str): The rule's name, one of those at the top of this file.
        message (str): What is wrong, and what it should be.
    """

    path:    str
    line:    int
    rule:    str
    message: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.message}"


def banner(title: str) -> str:
    """
    The banner for ``title``: ``# `` and the title between ``=``, ``BANNER_WIDTH`` wide.

    Args:
        title (str): The words, as they should read.
    Returns:
        str: The line; the extra ``=`` of an odd count goes on the left.
    """
    return "# " + f" {title} ".center(BANNER_WIDTH - 2, "=")


# ========================================= TOKENS =========================================

def keyword_edits(text: str) -> list[tuple[int, int, str]]:
    """
    Where a keyword argument or a default lacks its spaces around ``=``.

    Args:
        text (str): Python source.
    Returns:
        list[tuple[int, int, str]]: ``(line, column, " ")`` insertions, line from 1, in the
            order found; a ``=`` that needs one on each side gives two. Empty when the source
            cannot be tokenised (the other rules say nothing about it either).
    """
    edits: list[tuple[int, int, str]] = []
    depth    = 0
    lambdas: list[int] = []
    in_fstring = 0
    previous: tokenize.TokenInfo | None = None
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return []
    fstring_start = getattr(tokenize, "FSTRING_START", -1)
    fstring_end   = getattr(tokenize, "FSTRING_END", -2)
    for index, token in enumerate(tokens):
        if token.type == fstring_start:
            in_fstring += 1
        elif token.type == fstring_end:
            in_fstring -= 1
        elif token.type == tokenize.NAME and token.string == "lambda":
            lambdas.append(depth)
        elif token.type == tokenize.OP:
            if token.string in "([{":
                depth += 1
            elif token.string in ")]}":
                depth -= 1
            elif token.string == ":" and lambdas and lambdas[-1] == depth:
                lambdas.pop()
            elif token.string == "=" and in_fstring == 0 and (depth > 0 or lambdas):
                following = tokens[index + 1]
                if previous is not None and previous.end[0] == token.start[0] \
                        and previous.end[1] == token.start[1]:
                    edits.append((token.start[0], token.start[1], " "))
                if following.start[0] == token.end[0] and following.start[1] == token.end[1]:
                    edits.append((token.end[0], token.end[1], " "))
        if token.type not in (tokenize.NL, tokenize.COMMENT):
            previous = token
    return edits


def apply_insertions(text: str, edits: Iterable[tuple[int, int, str]]) -> str:
    """
    ``text`` with each insertion made.

    Args:
        text  (str):                              The source.
        edits (Iterable[tuple[int, int, str]]):   ``(line, column, insertion)``, line from 1.
    Returns:
        str: The source with them in, the last first so that no column moves.
    """
    lines = text.splitlines(keepends = True)
    for line, column, insertion in sorted(set(edits), reverse = True):
        lines[line - 1] = lines[line - 1][:column] + insertion + lines[line - 1][column:]
    return "".join(lines)


# ======================================== COLUMNS =========================================

@dataclass(frozen = True)
class Row:
    """
    One parameter or field written on a line of its own, where its columns are.

    Attributes:
        line     (int):        The line, from 1.
        name_end (int):        The column just after the name.
        type_at  (int):        The column where the type starts.
        type_end (int):        The column just after the type.
        equals   (int | None): The column of ``=`` before a default; ``None`` with no default.
        value_at (int | None): The column where the default starts; ``None`` with none.
    """

    line:     int
    name_end: int
    type_at:  int
    type_end: int
    equals:   int | None
    value_at: int | None


def char_column(line: str, byte_offset: int) -> int:
    """
    The character column of an ``ast`` byte offset in ``line``.

    Args:
        line        (str): The source line.
        byte_offset (int): ``col_offset`` or ``end_col_offset`` of a node, UTF-8 bytes.
    Returns:
        int: The same place, counted in characters.
    """
    return len(line.encode()[:byte_offset].decode(errors = "ignore"))


def row_of(
    lines:      Sequence[str],
    name:       str,
    name_at:    int,
    annotation: ast.expr,
    default:    ast.expr | None,
) -> Row | None:
    """
    The columns of one parameter or field, or ``None`` when it is not a row of its own line.

    Args:
        lines      (Sequence[str]): The source's lines.
        name       (str):           The name.
        name_at    (int):           Where the name starts, UTF-8 bytes in its line.
        annotation (ast.expr):      The type.
        default    (ast.expr | None): The default, if there is one.
    Returns:
        Row | None: ``None`` when the name, the type and the default are not on one line, or the
            line does not read ``name:  type`` (and ``= default``).
    """
    if annotation.end_lineno != annotation.lineno:
        return None
    line = lines[annotation.lineno - 1]
    if default is not None and default.lineno != annotation.lineno:
        return None
    start    = char_column(line, name_at)
    name_end = start + len(name)
    type_at  = char_column(line, annotation.col_offset)
    type_end = char_column(line, annotation.end_col_offset or 0)
    if not re.fullmatch(r":\s+", line[name_end:type_at]):
        return None
    if default is None:
        return Row(annotation.lineno, name_end, type_at, type_end, None, None)
    value_at = char_column(line, default.col_offset)
    between  = line[type_end:value_at]
    if not re.fullmatch(r"\s*=\s*", between):
        return None
    return Row(annotation.lineno, name_end, type_at, type_end, type_end + between.index("="), value_at)


def signature_rows(lines: Sequence[str], node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[Row]:
    """
    The rows of a function's parameters, when each has a line to itself.

    Args:
        lines (Sequence[str]):                  The source's lines.
        node  (ast.FunctionDef | ast.AsyncFunctionDef): The function.
    Returns:
        list[Row]: One row for each annotated parameter on a line of its own; empty when the
            parameters share lines (a one-line signature has no columns to align).
    """
    arguments = node.args
    positional = arguments.posonlyargs + arguments.args
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(arguments.defaults))
    defaults += list(arguments.defaults)
    pairs: list[tuple[ast.arg, ast.expr | None]] = list(zip(positional, defaults))
    pairs += list(zip(arguments.kwonlyargs, arguments.kw_defaults))
    if arguments.vararg is not None:
        pairs.append((arguments.vararg, None))
    if arguments.kwarg is not None:
        pairs.append((arguments.kwarg, None))
    every = [parameter.lineno for parameter, _ in pairs]
    if len(set(every)) != len(every):
        return []
    rows: list[Row] = []
    for parameter, default in pairs:
        if parameter.annotation is None:
            continue
        row = row_of(lines, parameter.arg, parameter.col_offset, parameter.annotation, default)
        if row is not None:
            rows.append(row)
    return rows


def field_runs(lines: Sequence[str], body: Sequence[ast.stmt]) -> list[list[Row]]:
    """
    The runs of fields in a class body: annotated names on consecutive lines, no ``ClassVar``.

    Args:
        lines (Sequence[str]):  The source's lines.
        body  (Sequence[ast.stmt]): The class's statements.
    Returns:
        list[list[Row]]: Each run of two fields or more, in order.
    """
    runs: list[list[Row]] = []
    run:  list[Row] = []
    for statement in body:
        row: Row | None = None
        if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name) \
                and "ClassVar" not in ast.unparse(statement.annotation):
            row = row_of(lines, statement.target.id, statement.target.col_offset,
                         statement.annotation, statement.value)
        if row is not None and (not run or run[-1].line + 1 == row.line):
            run.append(row)
            continue
        if len(run) > 1:
            runs.append(run)
        run = [row] if row is not None else []
    if len(run) > 1:
        runs.append(run)
    return runs


def column_problems(rows: Sequence[Row]) -> list[str]:
    """
    What is out of line among rows that should share their columns.

    Args:
        rows (Sequence[Row]): Parameters of one signature, or the fields of one run.
    Returns:
        list[str]: One sentence for the types and one for the defaults, when they differ.
    """
    problems: list[str] = []
    if len({row.type_at for row in rows}) > 1:
        problems.append("the types do not start in one column")
    if len({row.equals for row in rows if row.equals is not None}) > 1:
        problems.append("the defaults' = are not in one column")
    return problems


def aligned(lines: list[str], rows: Sequence[Row]) -> None:
    """
    Pads the lines of ``rows`` so that their types, and then their defaults, start in one column.

    Args:
        lines (list[str]):      The source's lines, changed in place (line endings kept).
        rows  (Sequence[Row]):  The rows to bring into line.
    """
    if not column_problems(rows):
        return
    type_at = max(row.name_end for row in rows) + 2
    types   = [row.type_end - row.type_at for row in rows if row.equals is not None]
    equals  = type_at + max(types, default = 0) + 1
    for row in rows:
        line  = lines[row.line - 1]
        ending = line[len(line.rstrip("\r\n")):]
        text  = line[:row.name_end] + ":" + " " * (type_at - row.name_end - 1)
        text += line[row.type_at:row.type_end]
        if row.equals is not None and row.value_at is not None:
            text += " " * (equals - len(text)) + "= " + line[row.value_at:].rstrip("\r\n")
        else:
            text += line[row.type_end:].rstrip("\r\n")
        lines[row.line - 1] = text + ending


def all_rows(tree: ast.Module, lines: Sequence[str]) -> list[list[Row]]:
    """
    Every group of rows in the module that should share columns.

    Args:
        tree  (ast.Module):   The parsed module.
        lines (Sequence[str]): Its source lines.
    Returns:
        list[list[Row]]: Each signature's rows (two or more) and each run of fields.
    """
    groups: list[list[Row]] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            rows = signature_rows(lines, node)
            if len(rows) > 1:
                groups.append(rows)
        elif isinstance(node, ast.ClassDef):
            groups += field_runs(lines, node.body)
    return groups


# ======================================== CHECKING ========================================

def private_methods(tree: ast.Module) -> dict[str, int]:
    """
    The methods of the module's classes that are private with one underscore.

    Args:
        tree (ast.Module): The parsed module.
    Returns:
        dict[str, int]: Each such name and the line of its definition.
    """
    found: dict[str, int] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for member in node.body:
                if isinstance(member, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                        and re.match(r"_[^_]", member.name):
                    found[member.name] = member.lineno
    return found


def check_module(path: str, text: str, snippet: bool = False) -> list[Violation]:
    """
    Every violation of the rules in one piece of source.

    Args:
        path    (str):  The name to report it under.
        text    (str):  The source.
        snippet (bool): True for a fence in a document: no module-level rules (the docstring and
            the future import), and a source that does not parse is left to the token rules.
    Returns:
        list[Violation]: In line order; empty when the style is kept.
    """
    found: list[Violation] = []
    lines = text.splitlines()
    for number, line in enumerate(lines, start = 1):
        if len(line) > LINE_LENGTH:
            found.append(Violation(path, number, "line-length", f"{len(line)} > {LINE_LENGTH}"))
        if BANNER.match(line) and line != banner(line[2:].strip(" =")):
            found.append(Violation(path, number, "banner",
                                   f"not centred at {BANNER_WIDTH}: {banner(line[2:].strip(' ='))}"))
    for line, column, _ in keyword_edits(text):
        found.append(Violation(path, line, "keyword-space",
                               f"column {column + 1}: a space either side of = in a keyword or default"))
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return sorted(found, key = lambda violation: violation.line)
    if not snippet:
        if ast.get_docstring(tree) is None and text.strip():
            found.append(Violation(path, 1, "module-docstring", "the module has no docstring"))
        if text.strip() and not re.search(r"^from __future__ import annotations$", text, re.M):
            found.append(Violation(path, 1, "future-import", "no `from __future__ import annotations`"))
    for rows in all_rows(tree, lines):
        for problem in column_problems(rows):
            found.append(Violation(path, rows[0].line, "aligned-columns", problem))
    methods = private_methods(tree)
    for name, line in methods.items():
        found.append(Violation(path, line, "private-method", f"`{name}` should be `_{name}`"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in methods:
            found.append(Violation(path, node.lineno, "private-method",
                                   f"`.{node.attr}` should be `._{node.attr}`"))
    return sorted(set(found), key = lambda violation: (violation.line, violation.rule))


def mend(text: str) -> str:
    """
    ``text`` with the spacing mended: keyword spaces, banners and aligned columns.

    Args:
        text (str): Python source.
    Returns:
        str: The same source with those rules kept; anything else is as it was.
    """
    text  = apply_insertions(text, keyword_edits(text))
    lines = text.splitlines(keepends = True)
    for number, line in enumerate(lines):
        stripped = line.rstrip("\r\n")
        if BANNER.match(stripped):
            lines[number] = banner(stripped[2:].strip(" =")) + line[len(stripped):]
    try:
        tree = ast.parse("".join(lines))
    except SyntaxError:
        return "".join(lines)
    for rows in reversed(all_rows(tree, "".join(lines).splitlines())):
        aligned(lines, rows)
    return "".join(lines)


# ======================================= SELECTING ========================================

FENCE = re.compile(r"^```(?:python|py)\s*\n(.*?)^```", re.M | re.S)
"""A fenced Python block in a document."""


def in_scope(path: str) -> bool:
    """
    Whether ``path`` (from the repository root) is held to the style.

    Args:
        path (str): A tracked file.
    Returns:
        bool: True for ``.py`` and ``.md`` files outside ``EXCLUDED``.
    """
    return path.endswith((".py", ".md")) and not path.startswith(EXCLUDED)


def tracked(root: Path) -> list[str]:
    """
    The files git tracks that are in scope.

    Args:
        root (Path): The repository root.
    Returns:
        list[str]: Paths from the root; the files below it when it is not a git checkout.
    """
    listing = subprocess.run(["git", "ls-files"], cwd = root, capture_output = True, text = True)
    if listing.returncode == 0:
        names = listing.stdout.splitlines()
    else:
        names = [str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()]
    return sorted(name for name in names if in_scope(name) and (root / name).is_file())


def pieces(path: str, text: str) -> list[tuple[str, int, str]]:
    """
    The pieces of Python in a file: the whole of a ``.py``, each fence of a ``.md``.

    Args:
        path (str): The file's name.
        text (str): Its contents.
    Returns:
        list[tuple[str, int, str]]: ``(name, first line, source)``; the first line is where the
            source starts in the file, from 0, so that a report can point into it.
    """
    if path.endswith(".py"):
        return [(path, 0, text)]
    return [(path, text[:found.start(1)].count("\n"), found.group(1)) for found in FENCE.finditer(text)]


def run(root: Path, names: Sequence[str], fix: bool) -> int:
    """
    Checks (or mends) the files and prints what is wrong.

    Args:
        root  (Path):          The repository root.
        names (Sequence[str]): The files, from the root.
        fix   (bool):          Rewrite the files with the spacing mended before checking.
    Returns:
        int: The number of violations left.
    """
    left = 0
    for name in names:
        file = root / name
        text = file.read_text(encoding = "utf-8")
        if fix:
            mended = text
            for _, _, source in pieces(name, text):
                if name.endswith(".md"):
                    mended = mended.replace(source, mend(source), 1)
                else:
                    mended = mend(source)
            if mended != text:
                file.write_text(mended, encoding = "utf-8")
                text = mended
        for label, first, source in pieces(name, text):
            for violation in check_module(label, source, snippet = name.endswith(".md")):
                print(Violation(label, violation.line + first, violation.rule, violation.message))
                left += 1
    return left


# ======================================= SELF-TEST ========================================

CLEAN = '''"""A module."""

from __future__ import annotations

from dataclasses import dataclass


@@BANNER@@

@dataclass(frozen = True)
class Thing:
    """A thing."""

    name:  str
    count: int

    def __size(self) -> int:
        return self.count


def make(
    name:  str,
    count: int        = 1,
    extra: str | None = None,
) -> Thing:
    """Make one."""
    return Thing(name = name, count = count)
'''
CLEAN = CLEAN.replace("@@BANNER@@", banner("THE THINGS"))
"""A module that keeps every rule; the control arms plant one violation each in it."""


def self_test() -> int:
    """
    Plants each violation in a clean module and holds that exactly its rule reports it.

    Returns:
        int: The number of arms that failed; 0 when the checker catches each and passes the control.
    """
    plants: dict[str, tuple[str, str]] = {
        "keyword-space":    ("Thing(name = name,", "Thing(name=name,"),
        "banner":           (banner("THE THINGS"), "# ==== THE THINGS ===="),
        "aligned-columns":  ("    name:  str\n", "    name: str\n"),
        "private-method":   ("def __size", "def _size"),
        "future-import":    ("from __future__ import annotations\n\n", ""),
        "module-docstring": ('"""A module."""\n\n', ""),
        "line-length":      ("    return Thing(", "    return " + "(" * 100 + "Thing("),
    }
    failed = 0
    control = [violation.rule for violation in check_module("clean.py", CLEAN)]
    if control:
        print(f"self-test: the clean module reports {control}")
        failed += 1
    for rule, (old, new) in plants.items():
        planted = CLEAN.replace(old, new, 1)
        rules   = {violation.rule for violation in check_module("planted.py", planted)}
        if planted == CLEAN or rule not in rules:
            print(f"self-test: a planted {rule} is not caught (got {sorted(rules)})")
            failed += 1
    spoiled = CLEAN.replace("Thing(name = name,", "Thing(name=name,", 1)
    spoiled = spoiled.replace("    name:  str\n", "    name: str\n")
    if mend(spoiled) != CLEAN:
        print("self-test: --fix does not restore the clean module")
        failed += 1
    if failed == 0:
        print(f"self-test: {len(plants)} planted violations caught, the control passes, --fix mends")
    return failed


# ========================================== MAIN ==========================================

def main(arguments: Sequence[str]) -> int:
    """
    The command line.

    Args:
        arguments (Sequence[str]): ``--fix``, ``--self-test`` and any file names.
    Returns:
        int: 0 when the style is kept (or the self-test passes), 1 otherwise.
    """
    if "--self-test" in arguments:
        return 1 if self_test() else 0
    root  = Path(__file__).resolve().parent.parent
    names = [argument for argument in arguments if not argument.startswith("--")] or tracked(root)
    left  = run(root, names, fix = "--fix" in arguments)
    if left:
        print(f"style_check: {left} violation(s); `python scripts/style_check.py --fix` mends spacing")
        return 1
    print(f"style_check: {len(names)} file(s) keep the style")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
