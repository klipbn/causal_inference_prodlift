"""Public packaging and lazy import guarantees."""

import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile


def test_light_import() -> None:
    code = """
import sys
import prodlift
assert not {"scipy.stats", "matplotlib", "sklearn"}.intersection(sys.modules)
"""
    subprocess.run([sys.executable, "-I", "-c", code], check=True)


def test_metadata() -> None:
    import prodlift

    assert prodlift.__version__ == version("prodlift")
    assert Path(prodlift.__file__).with_name("py.typed").exists()


def check_archives(directory: Path) -> None:
    """Check the two fresh artifacts from the build target."""
    (wheel,) = directory.glob("*.whl")
    (archive,) = directory.glob("*.tar.gz")
    assert wheel.stat().st_size < 1_000_000
    skill = Path("src/prodlift/agent/SKILL.md").read_bytes()
    with ZipFile(wheel) as package:
        assert package.read("prodlift/agent/SKILL.md") == skill
        assert "prodlift/py.typed" in package.namelist()
        assert all(
            path.startswith("prodlift/") or path.partition("/")[0].endswith(".dist-info")
            for path in package.namelist()
        )
    with open_tar(archive) as source:
        (member,) = [m for m in source if m.name.endswith("/src/prodlift/agent/SKILL.md")]
        stream = source.extractfile(member)
        assert member.isfile() and stream is not None and stream.read() == skill
        roots = {Path(item.name).parts[1] for item in source if item.isfile()}
        # Hatchling force-includes VCS ignore metadata when present.
        assert roots - {".gitignore"} == {
            "src",
            "README.md",
            "LICENSE",
            "CHANGELOG.md",
            "pyproject.toml",
            "PKG-INFO",
        }


if __name__ == "__main__":
    check_archives(Path(sys.argv[1]))
