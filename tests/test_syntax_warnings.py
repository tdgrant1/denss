"""Compile the package sources with SyntaxWarning treated as an error."""

import pathlib
import warnings

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES = sorted((ROOT / "denss").rglob("*.py")) + sorted((ROOT / "saxstats").glob("*.py"))


def test_no_syntax_warnings():
    assert SOURCES
    problems = []
    for path in SOURCES:
        source = path.read_text(encoding="utf-8")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compile(source, str(path), "exec")
        for item in caught:
            if issubclass(item.category, SyntaxWarning):
                problems.append(
                    f"{path.relative_to(ROOT)}:{item.lineno}: {item.message}"
                )
    assert problems == [], "\n".join(problems)
