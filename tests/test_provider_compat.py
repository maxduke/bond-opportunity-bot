"""Offline provider compatibility smoke tests for AKShare APIs."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import akshare as ak

ROOT = Path(__file__).resolve().parents[1]

_EXPECTED_KWARGS: dict[str, tuple[str, ...]] = {
    "bond_china_yield": ("start_date", "end_date"),
    "interest_rate_repo_hist_cm": ("start_date", "end_date"),
    "calendar_trade_date_hist_sina": (),
}


def _collect_referenced_akshare_apis() -> set[str]:
    names: set[str] = set()
    for folder in (ROOT / "src", ROOT / "scripts"):
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            ak_aliases = {"akshare"}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name == "akshare":
                            ak_aliases.add(alias.asname or "akshare")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in ak_aliases
                ):
                    names.add(node.attr)
    return names


def test_all_referenced_akshare_apis_exist_and_are_callable():
    referenced = _collect_referenced_akshare_apis()
    assert referenced == set(_EXPECTED_KWARGS)
    missing = [name for name in sorted(referenced) if not callable(getattr(ak, name, None))]
    assert missing == [], f"Missing or non-callable AKShare APIs: {missing}"


def test_akshare_called_signatures_accept_expected_kwargs():
    for func_name, kwargs in _EXPECTED_KWARGS.items():
        func = getattr(ak, func_name)
        sig = inspect.signature(func)
        bound = sig.bind_partial(**{key: "dummy" for key in kwargs})
        assert set(bound.arguments) == set(kwargs)
        unfulfilled = [
            param.name
            for param in sig.parameters.values()
            if param.name not in kwargs
            and param.default is inspect.Parameter.empty
            and param.kind
            in (
                inspect.Parameter.POSITIONAL_ONLY,
                inspect.Parameter.POSITIONAL_OR_KEYWORD,
                inspect.Parameter.KEYWORD_ONLY,
            )
        ]
        assert unfulfilled == [], f"{func_name} requires unpassed args: {unfulfilled}"
