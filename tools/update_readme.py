"""Refresh the registry tables with uv run --locked python tools/update_readme.py."""

from pathlib import Path

import prodlift as lift

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    rows = "\n".join(
        f"| `{row.id}` | {row.needs} | {row.tier} |" for row in lift.methods().itertuples()
    )
    for name in ("README.md", "README.ru.md"):
        path = ROOT / name
        before, table = path.read_text(encoding="utf-8").split("<!-- methods -->\n")
        header, _ = table.split("| --- | --- | --- |\n")
        _, after = table.split("<!-- /methods -->")
        path.write_text(
            f"{before}<!-- methods -->\n{header}| --- | --- | --- |\n{rows}\n<!-- /methods -->{after}",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
