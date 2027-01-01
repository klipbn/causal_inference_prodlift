"""Install the bundled skill into a local directory."""

import argparse
import os
from pathlib import Path

from prodlift.core.i18n import tr


def _install(target: Path) -> None:
    """Walk by directory descriptor to prevent symlink swaps."""
    content = Path(__file__).with_name("SKILL.md").read_bytes()
    if os.name == "nt":
        from ._windows import directory as windows_directory
        from ._windows import file_fd

        with (
            windows_directory(target, (), create=True) as parent,
            os.fdopen(file_fd(parent, "SKILL.md", write=True), "wb") as output,
        ):
            output.write(content)
        return
    flags = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY
    directory = os.open(target.anchor or ".", flags)
    try:
        for part in target.parts[int(target.is_absolute()) :]:
            if part == "..":
                raise ValueError
            try:
                os.mkdir(part, dir_fd=directory)
            except FileExistsError:
                pass
            child = os.open(part, flags, dir_fd=directory)
            os.close(directory)
            directory = child
        fd = os.open("SKILL.md", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644, dir_fd=directory)
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
    finally:
        os.close(directory)


def main() -> None:
    """Dispatch the local CLI."""
    parser = argparse.ArgumentParser(prog="python -m prodlift.agent")
    commands = parser.add_subparsers(required=True, dest="command")
    local = commands.add_parser("serve", help=tr("agent.serve"))
    local.add_argument("--data-dir", type=Path, required=True)
    local.add_argument("--report-dir", type=Path, required=True)
    install = commands.add_parser("install", help=tr("guide.install"))
    install.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "serve":
        from prodlift.core.errors import DataProblem, MissingExtra

        from .server import serve

        try:
            serve(args.data_dir, args.report_dir)
        except (DataProblem, MissingExtra) as error:
            parser.error(str(error))
        except OSError:
            parser.error(tr("agent.path"))
        return
    try:
        _install(args.target)
    except (OSError, ValueError):
        parser.error(tr("guide.destination"))


if __name__ == "__main__":
    main()
