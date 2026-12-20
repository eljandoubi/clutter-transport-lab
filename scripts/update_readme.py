"""Copy the tables of results/**/tables.md into README.md, or check that they match."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

SIDE_RUNS = {" (d = 16)": "d16", " (1,000,000 training vectors)": "n1e6"}
TITLE = re.compile(r"^\*\*(.+)\*\*$")


def parse_tables(text: str) -> dict[str, str]:
    """Map the title of each block of a tables.md file to its markdown table."""
    tables, title = {}, None
    for block in text.strip().split("\n\n"):
        if block.startswith("|"):
            if title is not None:
                tables[title] = block
            title = None
        else:
            title = block
    return tables


def load_tables(results: Path) -> dict[str, dict[str, str]]:
    """Tables of the main results folder and of each side-run folder."""
    folders = {"": results} | {
        suffix: results / name for suffix, name in SIDE_RUNS.items()
    }
    return {
        suffix: parse_tables((folder / "tables" / "tables.md").read_text())
        for suffix, folder in folders.items()
        if (folder / "tables" / "tables.md").exists()
    }


def refresh(readme: str, tables: dict[str, dict[str, str]]) -> tuple[str, list[str]]:
    """Replace every table that follows a bold title; also list the unknown titles."""
    lines, missing, i = readme.split("\n"), [], 0
    out: list[str] = []
    while i < len(lines):
        out.append(lines[i])
        found = TITLE.match(lines[i])
        if found and i + 2 < len(lines) and lines[i + 2].startswith("|"):
            title = found.group(1)
            suffix = next((s for s in SIDE_RUNS if title.endswith(s)), "")
            source = tables.get(suffix, {}).get(title.removesuffix(suffix))
            end = i + 2
            while end < len(lines) and lines[end].startswith("|"):
                end += 1
            if source is None:
                missing.append(title)
                out.extend(lines[i + 1 : end])
            else:
                out.extend(["", *source.split("\n")])
            i = end
            continue
        i += 1
    return "\n".join(out), missing


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--readme", default="README.md")
    p.add_argument("--results", default="results")
    p.add_argument("--check", action="store_true", help="exit 1 if a table differs")
    args = p.parse_args(argv)
    path = Path(args.readme)
    text = path.read_text()
    new, missing = refresh(text, load_tables(Path(args.results)))
    for title in missing:
        print("no table with this title in results:", title)
    if args.check:
        print("README tables match results" if new == text else "README tables differ")
        return int(new != text or bool(missing))
    path.write_text(new)
    return int(bool(missing))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
