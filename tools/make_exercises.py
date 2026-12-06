"""Regenerate the exercise files from solutions/ (for maintainers — learners don't need this).

In a solution file, code you should write yourself sits between two marker comments:

    #>> TODO: one-line hint
    ...reference code...
    #<<

The exercise copy keeps the hint and replaces the code with `raise NotImplementedError`.

Your work is safe: tools/generated.json records a fingerprint of every file this script writes.
An exercise file whose fingerprint has changed since (you edited it) is never overwritten.

Usage:  python tools/make_exercises.py            (update untouched exercises, keep the ones you edited)
        python tools/make_exercises.py --force    (overwrite everything, including your edits)
"""
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOL = ROOT / "solutions"
MANIFEST = Path(__file__).with_name("generated.json")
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


def fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def main(force=False):
    manifest = json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {}
    written, skipped = 0, []
    for src in sorted(SOL.rglob("*.py")):
        if "__pycache__" in src.parts:
            continue
        rel = str(src.relative_to(SOL))
        dst = ROOT / rel
        new = strip(src.read_text())
        if dst.exists():
            current = dst.read_text()
            if current == new:
                manifest[rel] = fingerprint(new)
                continue
            untouched = manifest.get(rel) == fingerprint(current)
            if not untouched and not force:
                skipped.append(rel)
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(new)
        manifest[rel] = fingerprint(new)
        written += 1
    MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    print(f"wrote {written} files")
    if skipped:
        print("kept your edited copies (use --force to overwrite):\n  " + "\n  ".join(skipped))


if __name__ == "__main__":
    main(force="--force" in sys.argv)
