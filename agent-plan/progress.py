"""Где агент находится в плане и что осталось.

Запуск из любой папки: python3 agent-plan/progress.py
Код возврата 0 — закрыто всё и записи не противоречат коду и истории Git.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PLAN = ROOT / "agent-plan"
GOALS = {"E": 0, "V": 1, "C": 2}
TIERS = {"experimental": 0, "validated": 1, "certified": 2}
READ_ONLY = (
    "research",
    "agent-plan/design.md",
    "agent-plan/release.md",
    "agent-plan/RUN.md",
    "agent-plan/progress.py",
    ":(glob)agent-plan/[01][0-9]-*.md",
)
MARK = re.compile(r"^[ \t\-*|>]*(✅|⚠|▶)\ufe0f?[ \t*|]*T(\d+\.\d+)\b[ \t*|.:—–-]*(.*)$", re.M)


def read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def git(*args: str) -> str:
    command = ["git", "-C", str(ROOT), "-c", "core.quotePath=false", *args]
    return subprocess.run(command, capture_output=True, text=True, encoding="utf-8").stdout


def load_tasks() -> dict[str, tuple[int, str, str]]:
    """Номер задачи -> фаза, название, файл."""
    found = {}
    for path in sorted(PLAN.glob("[01][0-9]-*.md")):
        for number, title in re.findall(r"^### T(\d+\.\d+)\. (.+)$", read(path), flags=re.M):
            found[number] = (int(number.split(".")[0]), title, path.name)
    return found


def load_waves(tasks: dict) -> list[list[str]]:
    """Волны из таблицы RUN.md §4. Задача, которой в таблице нет, идёт последней в своей фазе."""
    waves = []
    for chain in re.findall(r"^\| \d+ \| (T\d.*) \|$", read(PLAN / "RUN.md"), flags=re.M):
        waves += [re.findall(r"\d+\.\d+", group) for group in chain.split("→")]
    listed = {number for wave in waves for number in wave}
    waves += [[number] for number in tasks if number not in listed]
    return sorted(waves, key=lambda wave: int(wave[0].split(".")[0]))


def load_active() -> dict[str, str]:
    """Задачи с веткой task/T… -> в каком они состоянии."""
    found = {}
    for branch in git("for-each-ref", "--format=%(refname:short)", "refs/heads/task").split():
        number = branch.rpartition("T")[2]
        subjects = git("log", "--format=%s", f"HEAD..{branch}")
        done = re.search(rf"^T{re.escape(number)}\b", subjects, flags=re.M)
        found[number] = "код в ветке, нужны проверка и слияние" if done else "начата, коммита ещё нет"
    return found


def load_methods() -> dict[str, tuple[int, int]]:
    """ID метода из каталога -> фаза, целевой уровень."""
    found = {}
    for line in read(ROOT / "research" / "02-methods.md").splitlines():
        goal = re.search(r"\| *([CVE]), (\d+) \|$", line)
        if line.startswith("| `") and goal:
            for name in re.findall(r"`([a-z_]+\.[a-z_]+)`", line.split("|")[1]):
                found[name] = (int(goal[2]), GOALS[goal[1]])
    return found


def load_registry() -> tuple[dict[str, int], str]:
    """ID метода -> фактический уровень; второе значение — почему реестр не прочитан."""
    if not (ROOT / "src" / "prodlift").exists():
        return {}, "кода ещё нет"
    candidates = (ROOT / ".venv/bin/python", ROOT / ".venv/Scripts/python.exe")
    python = next((path for path in candidates if path.exists()), None)
    if python is None:
        return {}, "нет .venv, выполни uv sync"
    code = "import json, prodlift; m = prodlift.methods(); print(json.dumps(dict(zip(m['id'], m['tier']))))"
    run = subprocess.run([str(python), "-c", code], capture_output=True, text=True, cwd=ROOT, encoding="utf-8")
    if run.returncode:
        return {}, "реестр не открылся: " + (run.stderr.strip().splitlines() or ["нет вывода"])[-1]
    return {name: TIERS.get(tier, -1) for name, tier in json.loads(run.stdout.splitlines()[-1]).items()}, ""


def check_status(tasks: dict, marks: dict, closed: dict) -> list[str]:
    commits = set(re.findall(r"^T(\d+\.\d+)\b", git("log", "--format=%s"), flags=re.M))
    problems = [f"T{number}: такой задачи в плане нет" for number in marks if number not in tasks]
    for number, (mark, note) in closed.items():
        if not note:
            problems.append(f"T{number}: {mark} без пояснения")
        if number not in commits:
            problems.append(f"T{number}: закрыта, но нет коммита «T{number}: …»")
    return problems


def check_methods(methods: dict, registry: dict, why: str, finished: set, decisions: str) -> list[str]:
    due = {name: goal for name, (phase, goal) in methods.items() if phase in finished}
    if why:
        return [why] if finished else []
    problems = [f"{name}: фаза закрыта, а метода в реестре нет" for name in due if name not in registry]
    for name, goal in due.items():
        if name in registry and registry[name] < goal and name not in decisions:
            problems.append(f"{name}: уровень ниже цели, причины в DECISIONS.md нет")
    return problems


def check_plan(decisions: str) -> list[str]:
    problems, subject = [], ""
    if git("status", "--porcelain", "--", *READ_ONLY).strip():
        problems.append("research/ или файлы плана изменены и не закоммичены")
    for line in git("log", "--format=@%s", "--name-only", "--", *READ_ONLY).splitlines():
        if line.startswith("@"):
            subject = line[1:]
        elif line and re.match(r"T\d", subject) and not (line.endswith("golden.json") and "golden.json" in decisions):
            problems.append(f"коммит «{subject}» правит {line}, а это только для чтения")
    return problems


def check_code() -> list[str]:
    problems = []
    for path in sorted((ROOT / "src").rglob("*.py")):
        if re.search(r"NotImplementedError|\bTODO\b|\bFIXME\b", read(path)):
            problems.append(f"{path.relative_to(ROOT)}: заглушка в коде")
    for path in sorted((ROOT / "tests").rglob("*.py")):
        text = read(path)
        for found in re.finditer(r"\bmark\.(skip|xfail)\b", text):
            mark = re.split(r"\n\s*(?:@|def |async def |class )", text[found.end() :], maxsplit=1)[0]
            if "reason" not in mark:
                problems.append(f"{path.relative_to(ROOT)}: {found[1]} без причины")
    return problems


def next_steps(tasks: dict, closed: dict, status: str) -> list[str]:
    summaries = {int(number) for number in re.findall(r"^#+ Итог фазы (\d+)", status, flags=re.M)}
    waves, active = load_waves(tasks), load_active()
    for phase in sorted({task[0] for task in tasks.values()}):
        for wave in waves:
            todo = [number for number in wave if number not in closed and tasks.get(number, (0,))[0] == phase]
            if todo:
                notes = {number: f" ({active[number]})" if number in active else "" for number in todo}
                return [f"T{n}. {tasks[n][1]} — agent-plan/{tasks[n][2]}{notes[n]}" for n in todo]
        if phase not in summaries:
            return [f"конец фазы {phase} — agent-plan/RUN.md §5"]
    if not re.search(r"^#+ Готово к релизу", status, flags=re.M):
        return ["готовность к релизу — agent-plan/RUN.md §8"]
    return []


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    tasks, methods = load_tasks(), load_methods()
    if not tasks or not methods:
        print("Документов плана нет: нужны agent-plan/NN-*.md и research/02-methods.md")
        return 2
    status, decisions = read(PLAN / "STATUS.md"), read(PLAN / "DECISIONS.md")
    marks = {number: (mark, note.strip()) for mark, number, note in MARK.findall(status)}
    closed = {number: marks[number] for number in tasks if marks.get(number, ("▶", ""))[0] != "▶"}
    finished = {task[0] for task in tasks.values()} - {tasks[number][0] for number in tasks if number not in closed}
    registry, why = load_registry()

    warned = {number: note for number, (mark, note) in closed.items() if mark == "⚠"}
    print(f"Задачи: {len(closed)} из {len(tasks)}, из них ⚠ {len(warned)}")
    print(f"Методы в реестре: {len(set(registry) & set(methods))} из {len(methods)}" + (f" ({why})" if why else ""))
    for number, note in warned.items():
        print(f"  ⚠ T{number} — {note}")

    problems = check_status(tasks, marks, closed) + check_methods(methods, registry, why, finished, decisions)
    problems += check_plan(decisions) + check_code()
    if problems:
        print("Не сходится:", *problems, sep="\n  ")
    steps = next_steps(tasks, closed, status)
    if len(steps) > 1:
        print("Дальше, можно одновременно:", *steps, sep="\n  ")
    else:
        print(f"Дальше: {steps[0] if steps else 'всё закрыто'}")
    return 1 if steps or problems else 0


if __name__ == "__main__":
    sys.exit(main())
