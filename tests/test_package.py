"""Public packaging and lazy import guarantees."""

import re
import subprocess
import sys
import tomllib
from email.parser import BytesParser
from email.policy import default
from importlib.metadata import version
from pathlib import Path
from tarfile import open as open_tar
from zipfile import ZipFile

import prodlift as lift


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


def test_pypi_page(tmp_path: Path) -> None:
    project = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert project["readme"] == "PYPI.md"
    assert {"Documentation", "Repository", "Issues", "Changelog"} <= project["urls"].keys()
    page = Path(project["readme"]).read_text(encoding="utf-8")
    links = re.findall(r"\]\(([^)]+)\)", page)
    assert project["urls"]["Documentation"] in links
    assert all(link.startswith("https://") for link in links)
    (example,) = re.findall(r"^```python\n(.*?)^```", page, re.MULTILINE | re.DOTALL)
    assert example in Path("README.md").read_text(encoding="utf-8")
    # A published page cannot be edited, so it links to the files of its own version.
    own = lift.__version__.split(".dev")[0]
    assert set(re.findall(r"/v(\d[\w.]*)/", page)) == {own}
    tiers = lift.methods().tier.value_counts()
    assert all(f"{count} `{tier}`" in page for tier, count in tiers.items())
    result = subprocess.run(
        [sys.executable, "-I", "-c", example],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == "7.66 [7.15, 8.18] stop"
    assert "did.att_gt" in (tmp_path / "report.html").read_text(encoding="utf-8")


def check_archives(directory: Path) -> None:
    """Check the two fresh artifacts from the build target."""
    (wheel,) = directory.glob("*.whl")
    (archive,) = directory.glob("*.tar.gz")
    assert wheel.stat().st_size < 1_000_000
    skill = Path("src/prodlift/agent/SKILL.md").read_bytes()
    with ZipFile(wheel) as package:
        (info,) = [name for name in package.namelist() if name.endswith(".dist-info/METADATA")]
        metadata = BytesParser(policy=default).parsebytes(package.read(info))
        assert metadata["Description-Content-Type"] == "text/markdown"
        description = metadata.get_payload(decode=True).decode("utf-8")
        assert description.strip() == Path("PYPI.md").read_text(encoding="utf-8").strip()
        assert len(metadata.get_all("Project-URL")) >= 4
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
            "PYPI.md",
            "LICENSE",
            "CHANGELOG.md",
            "pyproject.toml",
            "PKG-INFO",
        }


if __name__ == "__main__":
    check_archives(Path(sys.argv[1]))
