"""Require a stable release tag and a dated changelog before building."""

import os
import re
from datetime import date
from pathlib import Path

import prodlift


def main() -> None:
    version = prodlift.__version__
    if (
        not re.fullmatch(r"\d+\.\d+\.\d+", version)
        or os.environ["GITHUB_REF"] != f"refs/tags/v{version}"
    ):
        raise SystemExit("Release tag must match the stable package version")
    log = Path("CHANGELOG.md").read_text(encoding="utf-8")
    heading = re.search(r"^## (.+)$", log, re.MULTILINE)
    match = re.fullmatch(
        rf"{re.escape(version)} \((\d{{4}}-\d{{2}}-\d{{2}})\)", heading[1] if heading else ""
    )
    if not match:
        raise SystemExit("Expected a dated release at the top of CHANGELOG.md")
    date.fromisoformat(match[1])


if __name__ == "__main__":
    main()
