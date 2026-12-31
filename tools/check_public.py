"""Check tracked text, staged changes and reachable history before publication."""

import os
import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "home path": r"(?:/(?:home|Users)/[^/\s]+|[A-Z]:[\\/]Users[\\/][^\\/\s]+)",
    "email": r"\w[\w.+%-]*@[\w.-]+\.[a-z]{2,}\b",
    "token": r"(?<!\w)(?:pypi-|gh[pours]_|sk-|github_pat_)[\w-]{8,}",
    "internal domain": r"\b[\w.-]+\.(?:internal|intranet|corp|local|lan)\b",
}


def git(*args: str) -> str:
    """Keep Git diagnostics private, including errors about invalid paths."""
    return subprocess.run(["git", *args], capture_output=True, check=True).stdout.decode(
        "utf-8", errors="replace"
    )


def rules() -> dict[str, re.Pattern[str]]:
    patterns = {label: re.compile(regex, re.IGNORECASE) for label, regex in PATTERNS.items()}
    if "PRODLIFT_FORBIDDEN_FILE" in os.environ:
        text = Path(os.environ["PRODLIFT_FORBIDDEN_FILE"]).read_text(encoding="utf-8")
        words = [re.escape(s.strip()) for s in text.splitlines() if s.strip()]
        if words:
            patterns["private term"] = re.compile("|".join(words), re.IGNORECASE)
    return patterns


def scan(label: str, content: str, patterns: dict[str, re.Pattern[str]]) -> bool:
    """Report locations, never matching text."""
    found = False
    for kind, regex in patterns.items():
        if match := regex.search(content):
            number = content.count("\n", 0, match.start()) + 1
            print(f"{label}:{number}: {kind}", file=sys.stderr)
            found = True
    return found


def main() -> int:
    try:
        patterns = rules()
        failed = False
        for name in git("ls-files", "-z").split("\0"):
            if not name:
                continue
            path = Path(name)
            private = scan("filename", name, patterns)
            failed |= private
            if path.is_symlink() or not path.is_file():
                continue
            data = path.read_bytes()
            if b"\x00" not in data:
                label = "[redacted]" if private else ascii(name)[1:-1]
                failed |= scan(label, data.decode("utf-8", errors="replace"), patterns)
        failed |= scan("index", git("diff", "--cached", "--no-ext-diff", "-U0"), patterns)
        history = git(
            "log",
            "--format=%B",
            "--diff-merges=first-parent",
            "-p",
            "-U0",
            "--no-ext-diff",
            "--root",
        )
        failed |= scan("history", history, patterns)
        for line in git("log", "--format=%h %ae").splitlines():
            commit, _, email = line.partition(" ")
            if not re.fullmatch(r"[^@\s]+@users\.noreply\.github\.com", email, re.IGNORECASE):
                print(f"{commit}: invalid author address", file=sys.stderr)
                failed = True
        return int(failed)
    except (OSError, ValueError, subprocess.CalledProcessError):
        print("Cannot read Git repository or configured forbidden file.", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
