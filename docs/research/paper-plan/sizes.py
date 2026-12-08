#!/usr/bin/env python3
"""Where draft 6's pages go: the first page of every numbered section in paper.pdf, and the
words of body text in every section of paper.tex, so the split of PLAN-draft-7.md section 4 is
sized from the paper and not from memory. Standard library only; needs `pdftotext` (poppler).

    python3 sizes.py > sizes.txt

Words are whitespace-separated tokens of the .tex source with comments removed, so they count
LaTeX markup and captions; they rank sections, they are not a word count of the printed text.
"""

import re
import subprocess
from pathlib import Path

PAPER = Path(__file__).resolve().parents[2] / "papers" / "polyhedral-gravity"
HEADING = re.compile(r"^(?:\d(?:\.\d)? |[A-D] )[A-Z]")


def pages_of_headings(pdf):
    """Return (page count, {heading text: first page}) from pdftotext, page by page."""
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output = True, text = True, check = True).stdout
    count = int(re.search(r"Pages:\s+(\d+)", info).group(1))
    found = {}
    for page in range(1, count + 1):
        text = subprocess.run(["pdftotext", "-f", str(page), "-l", str(page), str(pdf), "-"],
                              capture_output = True, text = True, check = True).stdout
        for line in text.splitlines():
            if HEADING.match(line) and line not in found:
                found[line] = page
    return count, found


def words_of_sections(tex):
    """Return [(command, title, words)] for every \\section and \\subsection of the source."""
    body = "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())
    parts = re.split(r"(\\(?:sub)?section\*?\{[^}]*\})", body)
    rows = []
    for head, chunk in zip(parts[1::2], parts[2::2]):
        cmd, title = re.match(r"\\((?:sub)?section\*?)\{([^}]*)\}", head).groups()
        rows.append((cmd, title, len(chunk.split())))
    return rows


def main():
    count, found = pages_of_headings(PAPER / "paper.pdf")
    print(f"paper.pdf: {count} pages [measured]")
    print("first page of each heading [measured]:")
    for line, page in found.items():
        print(f"  p{page:>2}  {line}")
    print("words of .tex per section, markup included [measured]:")
    total = 0
    for cmd, title, words in words_of_sections((PAPER / "paper.tex").read_text()):
        total += words
        mark = "  " if cmd == "section" else "    "
        print(f"{mark}{words:>5}  {title}")
    print(f"  total {total}")


if __name__ == "__main__":
    main()
