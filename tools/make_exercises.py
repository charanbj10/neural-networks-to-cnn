"""Regenerate the exercise files from solutions/ (for maintainers — learners don't need this).

In a solution file, code you should write yourself sits between two marker comments:

    #>> TODO: one-line hint
    ...reference code...
    #<<

The exercise copy keeps the hint and replaces the code with `raise NotImplementedError`.
Usage:  python tools/make_exercises.py            (refuses to overwrite files you have edited)
        python tools/make_exercises.py --force    (overwrite everything)
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOL = ROOT / "solutions"
START = re.compile(r"^(\s*)#>>\s*(.*)$")
END = re.compile(r"^\s*#<<\s*$")


def strip(text: str) -> str:
    out, inside = [], False
    for line in text.splitlines(keepends=True):
        if not inside and (m := START.match(line)):
            indent, hint = m.group(1), m.group(2) or "TODO"
            out.append(f"{indent}# {hint}\n")
            out.append(f"{indent}raise NotImplementedError(\"{hint.replace(chr(34), chr(39))}\")\n")
            inside = True
        elif inside and END.match(line):
            inside = False
        elif not inside:
            out.append(line)
    if inside:
        raise ValueError("unclosed #>> block")
    return "".join(out)


def main(force=False):
    written, skipped = 0, []
    for src in sorted(SOL.rglob("*.py")):
        if "__pycache__" in src.parts:
            continue
        dst = ROOT / src.relative_to(SOL)
        new = strip(src.read_text())
        if dst.exists() and not force and dst.read_text() != new:
            skipped.append(str(dst.relative_to(ROOT)))
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(new)
        written += 1
    print(f"wrote {written} files")
    if skipped:
        print("kept your edited copies (use --force to overwrite):\n  " + "\n  ".join(skipped))


if __name__ == "__main__":
    main(force="--force" in sys.argv)
