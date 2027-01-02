"""Keep both translations of the README runnable, complete and equal."""

import ast
import re
import runpy
import warnings
from operator import attrgetter
from pathlib import Path

import pytest

import prodlift as lift
from docs._ext import shared
from docs._ext.catalog import GROUPS, purpose
from tools import draw_readme
from tools.update_readme import EXAMPLE, PAGES, catalogue, output

DOCS = "https://klipbn.github.io/causal_inference_prodlift/"
REPO = "https://github.com/klipbn/causal_inference_prodlift/"
TEXT = {lang: Path(name).read_text(encoding="utf-8") for name, lang in PAGES.items()}
LANGS = pytest.mark.parametrize("lang", TEXT)
CODE = re.compile(r"^```python\n(.*?)^```", re.MULTILINE | re.DOTALL)


EXAMPLES = [
    pytest.param(
        found[1],
        found[3],
        id=f"{lang}-{k}",
        marks=[pytest.mark.sql] if "duckdb" in found[1] else [],
    )
    for lang, page in TEXT.items()
    for k, found in enumerate(EXAMPLE.finditer(page))
]


@pytest.mark.parametrize(("code", "printed"), EXAMPLES)
def test_example(code: str, printed: str) -> None:
    """Run what a reader would paste. Every warning they would see is an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.simplefilter("ignore", DeprecationWarning)
        assert output(code) == printed


def test_translated_code() -> None:
    """Only comments, output language and Russian strings may differ."""
    pairs = zip(CODE.findall(TEXT["en"]), CODE.findall(TEXT["ru"]), strict=True)
    for english, russian in pairs:
        russian = russian.replace('.summary("ru")', ".summary()").replace('    lang="ru",\n', "")
        a, b = ast.parse(english), ast.parse(russian)
        for x, y in zip(ast.walk(a), ast.walk(b), strict=True):
            if isinstance(y, ast.Constant) and re.search("[а-яё]", str(y.value).lower()):
                assert isinstance(x, ast.Constant) and isinstance(x.value, str)
                x.value = y.value
        assert ast.dump(a) == ast.dump(b)


def test_same_structure() -> None:
    """Both pages have the same sections, pictures, tables and code in the same order."""
    shape = re.compile(
        r'^#+ |<a id="[\w-]+">|^```\w+|^\| -|<details|readme/\w+\.svg|methods/[\w.]+\.html',
        re.MULTILINE,
    )
    assert shape.findall(TEXT["en"]) == shape.findall(TEXT["ru"])


def test_quick_start_numbers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The prose and the tables quote the first example."""
    monkeypatch.chdir(tmp_path)
    Path("first.py").write_text(CODE.findall(TEXT["en"])[0], encoding="utf-8")
    state = runpy.run_path("first.py")
    df, study = state["df"], state["study"]
    effect, money = study.result.effect, study.result.money
    (absolute, low, high), (relative, *limits) = effect.absolute, effect.relative
    quotes = {
        "en": [
            f"{absolute:.2f} [{low:.2f}, {high:.2f}] orders",
            f"{relative:.2f} [{limits[0]:.2f}, {limits[1]:.2f}], a gain of {relative:.0%}",
            f"{effect.observed:.1f} orders with delivery, {effect.counterfactual:.1f} expected",
            f"takes {money.breakeven_effect:.2f} orders",
            f"The effect is {absolute:.2f} orders with a 95% interval from {low:.2f} to {high:.2f}.",
        ],
        "ru": [
            f"{absolute:.2f} [{low:.2f}; {high:.2f}] заказа",
            f"{relative:.2f} [{limits[0]:.2f}; {limits[1]:.2f}], то есть прирост {relative:.0%}",
            f"{effect.observed:.1f} заказа с доставкой, без неё ожидалось {effect.counterfactual:.1f}",
            f"нужно {money.breakeven_effect:.2f} заказа",
            f"Эффект {absolute:.2f} заказа, 95%-й интервал от {low:.2f} до {high:.2f}.",
        ],
    }
    assert study.result.effect.claim == "causal_if"
    for lang, phrases in quotes.items():
        for phrase in phrases:
            # Russian writes a decimal comma.
            quote = phrase if lang == "en" else re.sub(r"(\d)\.(\d)", r"\1,\2", phrase)
            assert quote in TEXT[lang]
        rows = re.findall(r"^\| (\d+) \| (\d+) \| (.*) \|$", TEXT[lang], re.MULTILINE)
        assert len(rows) == 3
        for city, week, rest in rows:
            row = df[(df.city == int(city)) & (df.week == int(week))].iloc[0]
            assert f"{row.orders:.1f} | {row.launch:.0f} | {row['size']:.2f}" == rest


@LANGS
def test_counts(lang: str) -> None:
    tiers = lift.methods().tier.value_counts()
    proven = tiers["certified"] + tiers["validated"]
    assert re.search(rf"^- {tiers.sum()} .*\b{proven} ", TEXT[lang], re.MULTILINE)
    for tier, count in tiers.items():
        assert f"| `{tier}` | {count} | " in TEXT[lang]


@LANGS
def test_catalogue(lang: str) -> None:
    """Every registered method has a purpose, its arguments and a link."""
    ids = [key for group in GROUPS for key in group["methods"]]
    assert sorted(ids) == sorted(lift.methods().id)
    assert f"<!-- methods -->\n\n{catalogue(lang)}\n\n<!-- /methods -->" in TEXT[lang]
    for key in ids:
        assert callable(attrgetter(key)(lift))
        text = purpose(key, lang)
        assert text == text.strip() and not text.endswith(".") and "|" not in text
        assert bool(re.search("[а-яё]", text.lower())) == (lang == "ru")


@LANGS
def test_commands(lang: str) -> None:
    assert "```sh\npython -m pip install prodlift\n```" in TEXT[lang]
    example = Path("examples/quickstart.py").read_text(encoding="utf-8")
    assert f"```python\n{example}```" in TEXT[lang]


@pytest.mark.parametrize("name", [*PAGES, "agent-plan/README.md"])
def test_links(name: str) -> None:
    page = Path(name)
    text = CODE.sub("", page.read_text(encoding="utf-8"))
    links = re.findall(r'\]\(([^)]+)\)|(?:href|src|srcset)="([^"]+)"', text)
    anchors = set(re.findall(r'<a id="([\w-]+)">', text))
    images = re.findall(r"<img [^>]*>", text)
    assert all(re.search(r'alt="', image) for image in images)
    for link in {markdown or html for markdown, html in links}:
        target, _, anchor = link.partition("#")
        if not target:
            assert anchor in anchors, link
        elif "://" in link:
            assert link.startswith((DOCS, REPO, "https://pypi.org/", "https://img.shields.io/"))
        else:
            assert (page.parent / target).exists(), link


def test_pictures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Redraw everything. Coordinates may differ by rounding."""
    monkeypatch.setattr(draw_readme, "OUT", tmp_path)
    draw_readme.main()
    saved = Path("docs/_static/readme")
    names = {path.name for path in tmp_path.iterdir()}
    assert names == {path.name for path in saved.iterdir()}
    assert all(f"readme/{name}" in "".join(TEXT.values()) for name in names)
    number = re.compile(r"\d+(?:\.\d+)?")
    for name in names:
        old, new = ((folder / name).read_text(encoding="utf-8") for folder in (saved, tmp_path))
        assert number.sub("#", old) == number.sub("#", new)
        assert [*map(float, number.findall(old))] == pytest.approx(
            [*map(float, number.findall(new))], abs=0.11
        )


@LANGS
def test_site_pages(lang: str, tmp_path: Path) -> None:
    """The site shows the same examples and the same catalogue."""
    shared.generate(tmp_path)
    folder = tmp_path if lang == "en" else tmp_path / "ru"
    guide = (folder / "guide.md").read_text(encoding="utf-8")
    first, *rest = CODE.findall(TEXT[lang])
    assert CODE.findall(guide) == rest and first not in guide
    docs = Path("docs") if lang == "en" else Path("docs/ru")
    for link in re.findall(r'src="([^"]+)"|\]\((?!http)([^)#]+)', CODE.sub("", guide)):
        assert (docs / "".join(link)).exists(), link
    table = shared.methods(lang, "{}.md")
    assert all(table.count(f"| [`{key}`]({key}.md) | ") == 1 for key in lift.methods().id)
    russian = (tmp_path / "ru/methods.md").read_text(encoding="utf-8")
    assert russian.count("](../methods/") == len(lift.methods())
