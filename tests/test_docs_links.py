"""Relative links in the repo's Markdown files must lead somewhere (issue #78)."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"\]\(([^)\s]+)\)")


def broken_links(text: str, folder: Path) -> list[str]:
    """Relative link targets in ``text`` that do not exist, seen from ``folder``."""
    targets = (m.group(1).split("#")[0] for m in LINK.finditer(text))
    return [
        t for t in targets
        if t and not re.match(r"[a-z][a-z+.-]*:", t) and not (folder / t).exists()
    ]


def is_ignored(path: Path) -> bool:
    """A file that git ignores is generated, so a fresh checkout does not have it."""
    return subprocess.run(
        ["git", "-C", str(ROOT), "check-ignore", "-q", str(path.resolve())],
        check = False,
    ).returncode == 0


def test_every_relative_link_exists():
    files = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files", "*.md"],
        capture_output = True, text = True, check = True,
    ).stdout.splitlines()
    assert files
    broken = {}
    for path in (ROOT / name for name in files):
        if not path.exists():
            continue
        found = [
            t for t in broken_links(path.read_text(), path.parent)
            if not is_ignored(path.parent / t)
        ]
        if found:
            broken[str(path.relative_to(ROOT))] = found
    assert not broken, "\n".join(f"{k}: {v}" for k, v in broken.items())


def test_a_broken_link_is_found():
    text = "[a](README.md) [b](gone.md#part) [c](https://x.org/y) [d](#here)"
    assert broken_links(text, ROOT) == ["gone.md"]
