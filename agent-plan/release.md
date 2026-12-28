# Релиз на GitHub и PyPI

Репозиторий `klipbn/causal_inference_prodlift`, пакет `prodlift`. Публикация идёт из GitHub Actions через Trusted Publishing: токен PyPI нигде не хранится, каждую версию человек подтверждает кнопкой.

---

## 1. Версии

| Версия | После фазы | Что внутри |
|---|---|---|
| 0.1.0 | 5, точка M1 | DiD, синтетический контроль, ряды, `Study`, деньги, отчёт |
| 0.2.0 | 7, точка M2 | эксперименты, SQL, switchback, гео, общий бюджет |
| 0.3.0 | 9 | наблюдательные данные, чувствительность, порог, инструмент |
| 0.4.0 | 11 | uplift (M3), долгий срок, объяснение изменений |
| 0.5.0 | 13 | граф, мосты, сайт, навык и MCP |
| 1.0.0 | 14, точка M4 | закреплённый интерфейс и доказательства |

Весь план за один запуск ([RUN.md](RUN.md)) даёт одну первую версию — 0.9.0 из ветки `autopilot`: в ней всё, что в таблице, но интерфейс ещё можно менять. 1.0.0 выходит после того, как библиотекой поработали люди.

Имя на PyPI закрепляет только первая публикация. Чтобы занять его раньше, выпусти `0.1.0a1` после фазы 3: семейство `did.*` уже полезно, а `pip` не ставит предварительные версии без просьбы.

---

## 2. Один раз, руками человека

Сначала подтверди имя `prodlift`: после первой публикации проект на PyPI не переименовать, можно только завести новый. До неё имя меняется заменой в `design.md`, фазах и коде.

1. **PyPI** → Account → Publishing → Add a new pending publisher: проект `prodlift`, владелец `klipbn`, репозиторий `causal_inference_prodlift`, файл `release.yml`, окружение `pypi`.
2. **GitHub** → Settings → Environments → New environment `pypi`: Required reviewers — ты сам, Deployment tags — `v*`.
3. **GitHub** → Settings → Rules → новое правило для `main`: изменения через PR, зелёный CI обязателен, без force push.
4. После фазы 13: Settings → Pages → Source: GitHub Actions.

Проверка: опечатка в любом поле п. 1 даёт при публикации ошибку «Non-user identities cannot create new projects».

---

## 3. Что делает `release.yml`

Запускается событием `release: published`. Права по умолчанию пустые, действия закреплены по SHA.

| Задание | Что делает |
|---|---|
| `build` | сверяет тег `vX.Y.Z` с `prodlift.__version__` и `CHANGELOG.md`, один раз собирает wheel и sdist, `twine check --strict`, сохраняет артефакт |
| `smoke` | ставит этот wheel в чистое окружение на 3.11 и 3.15, запускает `examples/quickstart.py` |
| `publish` | `needs: [build, smoke]`, окружение `pypi`, `id-token: write`, `pypa/gh-action-pypi-publish`; подписи подлинности создаются сами |

Задание `publish` живёт в самом `release.yml`: переиспользуемые workflow и `pull_request_target` Trusted Publishing не поддерживает.

---

## 4. Чек-лист перед релизом

Агент проходит его в конце фазы, вывод команд — в `STATUS.md`.

- [ ] Все задачи фаз этой версии `✅`; `⚠` перечислены в `CHANGELOG.md` как известные ограничения.
- [ ] Версия одинакова в `src/prodlift/__init__.py` и `CHANGELOG.md`, дата проставлена.
- [ ] `make check`, `PRODLIFT_REQUIRE_DATA=1 make golden`, `make coverage`, `make build` зелёные.
- [ ] `make public` чистый, `git log -p` ветки просмотрен: нет внутренних имён, путей, почты, токенов; авторы коммитов — адреса `noreply`.
- [ ] Перед первым релизом человек подтвердил имя `prodlift`, ответ записан в `DECISIONS.md`.
- [ ] Wheel до 1 МБ, внутри только `prodlift/`; в sdist нет `agent-plan/` и `research/`. Примеры README выполнены из wheel.
- [ ] `https://pypi.org/pypi/prodlift/json`: перед первым релизом 404, дальше — нет такой версии.
- [ ] `git status` чистый, `git remote -v` ведёт в `klipbn/causal_inference_prodlift`.
- [ ] Уровни методов на странице README совпадают с `lift.methods()`.

---

## 5. Промпт релиза

Человек вставляет его в новую сессию и меняет номер версии и фазы:

```
Выпусти prodlift 0.1.0 по agent-plan/release.md §4 и §6. Ветка phase-05.
Разрешаю для этой версии: push ветки и тега v0.1.0, PR в main и его слияние после зелёного CI, GitHub Release v0.1.0, публикацию 0.1.0 на PyPI через release.yml. Окружение pypi подтвержу сам.
```

---

## 6. Шаги агента

1. Пройди §4 заново на текущем коммите. Есть красный пункт — остановись и сообщи.
2. Push ветки, PR: `gh pr create --repo klipbn/causal_inference_prodlift --base main`. Дождись CI: `gh pr checks --watch`.
3. Слияние: `gh pr merge --merge`. Обнови локальный `main`, проверь, что CI на нём зелёный.
4. Тег на коммите слияния: `git tag -a vX.Y.Z -m "prodlift X.Y.Z"`, push только этого тега.
5. `gh release create vX.Y.Z --repo klipbn/causal_inference_prodlift --verify-tag --title "prodlift X.Y.Z" --notes-file <раздел CHANGELOG>`.
6. Скажи человеку, что `publish` ждёт подтверждения, и дай ссылку на запуск.
7. После публикации пройди §7.

---

## 7. Проверка после публикации

- [ ] `uv run --no-project --isolated --refresh --python 3.11 --with prodlift==X.Y.Z python -c "import prodlift; print(prodlift.__version__)"`, то же на 3.15.
- [ ] `examples/quickstart.py` работает с пакетом из PyPI, запуск из пустой папки.
- [ ] SHA-256 файлов на PyPI равны артефакту сборки; на странице есть описание, ссылки, подписи подлинности.
- [ ] GitHub Release открыт, тег указывает на коммит слияния.
- [ ] В `main` версия следующая с `.dev0`, в `STATUS.md` — ссылки и результат.

---

## 8. Если пошло не так

| Что видно | Причина | Что делать |
|---|---|---|
| `Non-user identities cannot create new projects` | не совпало поле ожидающего издателя | человек сверяет §2 п. 1, задание перезапускается |
| `invalid-publisher` | другой владелец, файл или окружение | то же |
| `File already exists` | версия уже загружалась | поднять номер; загрузить тот же номер ещё раз нельзя, даже после удаления |
| `smoke` красный | пакет не ставится или не работает | удалить релиз и тег, исправить, повторить с тем же номером: на PyPI он ещё не попал |
| Ошибка найдена после публикации | — | исправление в X.Y.(Z+1); если версия опасна, человек отзывает её кнопкой Yank |
| Trusted Publishing настроить не получается | — | запасной путь `uvx twine upload dist/*` с токеном из `~/.pypirc`: только после отдельного «да», токен не печатать |
