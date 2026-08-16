"""Каждая ячейка рецепта обязана быть САМОДОСТАТОЧНОЙ.

Дефект пойман в бою 2026-08-16: Кирилл сменил среду Colab, рантайм
перезапустился, переменные стёрлись — а вывод старой ячейки остался на
экране и создавал впечатление, что всё на месте. Следующая ячейка упала
с NameError: name 'DATA' is not defined.

Моя ошибка была не в ячейке, а в проверке: я проверял КОД (репозиторий,
тесты, согласованность рецепта) и ни разу не проверил ТО, ЧТО ОТДАЮ.
Обещание «быть внимательнее» ничего не стоит — поэтому здесь машина,
а не обещание.

Тест разбирает python-блоки из docs/COLAB_BLOCK_A.md и требует: всякое
имя, которое блок ЧИТАЕТ, он должен сам же и определить (присвоением,
импортом, циклом, comprehension) — либо это встроенное имя.
"""
import ast
import builtins
import io
import os
import re

RECIPE = os.path.join(os.path.dirname(__file__), "..", "docs", "COLAB_BLOCK_A.md")
BUILTINS = set(dir(builtins))


def _python_blocks(text):
    return re.findall(r"```python\n(.*?)```", text, re.S)


def _strip_ipython(src):
    """Убрать !shell и %magic — это не Python и в AST не разбирается."""
    out = []
    for line in src.split("\n"):
        st = line.lstrip()
        if st.startswith("!") or st.startswith("%"):
            # сохранить $ПЕРЕМЕННЫЕ из shell-строки как чтение имени
            for name in re.findall(r'\$"?(\w+)"?', line):
                out.append(f"_ = {name}")
            continue
        out.append(line)
    return "\n".join(out)


def _defined_and_used(src):
    tree = ast.parse(src)
    defined, used = set(), set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            (defined if isinstance(n.ctx, ast.Store) else used).add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for a in n.names:
                defined.add((a.asname or a.name).split(".")[0])
        elif isinstance(n, ast.FunctionDef):
            defined.add(n.name)
        elif isinstance(n, (ast.For, ast.comprehension)):
            tgt = n.target
            if isinstance(tgt, ast.Name):
                defined.add(tgt.id)
    return defined, used


def test_every_cell_defines_what_it_reads():
    text = io.open(RECIPE, encoding="utf-8").read()
    blocks = _python_blocks(text)
    assert blocks, "в рецепте не нашлось ни одного python-блока"
    problems = []
    for i, blk in enumerate(blocks, 1):
        src = _strip_ipython(blk)
        if not src.strip():
            continue
        try:
            defined, used = _defined_and_used(src)
        except SyntaxError as e:
            problems.append(f"ячейка {i}: не разбирается ({e})")
            continue
        missing = sorted(used - defined - BUILTINS)
        if missing:
            problems.append(f"ячейка {i}: читает, но не определяет {missing}")
    assert not problems, (
        "ЯЧЕЙКИ ЗАВИСЯТ ОТ НЕВИДИМОГО СОСТОЯНИЯ — после перезапуска среды "
        "они упадут с NameError:\n  " + "\n  ".join(problems))
