"""Run one analysis snippet from a JSON payload.

The host sends this file to the sandbox container with ``python -c``.
The container prints one JSON object and does not write a file.
"""

from __future__ import annotations

import io
import json
import sys
import traceback
from contextlib import redirect_stdout

import numpy as np
import pandas as pd

_BUILTIN_NAMES = (
    "abs",
    "all",
    "any",
    "bool",
    "dict",
    "enumerate",
    "float",
    "int",
    "isinstance",
    "len",
    "list",
    "max",
    "min",
    "print",
    "range",
    "round",
    "set",
    "sorted",
    "str",
    "sum",
    "tuple",
    "zip",
    "Exception",
    "IndexError",
    "KeyError",
    "TypeError",
    "ValueError",
    "ZeroDivisionError",
)


def _plain(value: object) -> object:
    """Convert pandas and numpy values into JSON-ready Python values."""
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _builtins() -> dict:
    """Return the same limited builtins the host used to inject."""
    import builtins

    return {name: getattr(builtins, name) for name in _BUILTIN_NAMES}


def execute_payload(payload: dict) -> dict:
    """Exec one snippet and return a JSON-ready result object.

    Args:
        payload: Snippet, prior results, and the seasonality module source.

    Returns:
        ``success``, ``result`` or ``error``, captured ``stdout``, and
        the seasonal frames when the snippet called
        ``compute_seasonal_tables``.
    """
    module: dict = {"__name__": "seasonality"}
    exec(payload["seasonality"], module)  # noqa: S102
    seasonal = module["compute_seasonal_tables"]
    captured: dict[str, object] = {"subject": None, "comp": None}

    def compute_seasonal_tables(monthly: pd.DataFrame):
        """Compute both seasonal tables and remember them for the host."""
        subject, comp = seasonal(monthly)
        captured["subject"] = subject
        captured["comp"] = comp
        return subject, comp

    namespace = {
        "__builtins__": _builtins(),
        "pd": pd,
        "np": np,
        "compute_seasonal_tables": compute_seasonal_tables,
    }
    for name, value in (payload.get("prior_results") or {}).items():
        namespace[name] = value
    stdout = io.StringIO()
    try:
        with redirect_stdout(stdout):
            exec(payload["code"], namespace)  # noqa: S102
    except Exception:
        return {
            "success": False,
            "error": traceback.format_exc(),
            "stdout": stdout.getvalue(),
            "seasonal_subject": None,
            "seasonal_comp": None,
        }
    return {
        "success": True,
        "result": _plain(namespace.get("result")),
        "stdout": stdout.getvalue(),
        "seasonal_subject": _plain(captured["subject"]),
        "seasonal_comp": _plain(captured["comp"]),
    }


def main() -> None:
    """Read one payload from stdin and print one JSON object."""
    payload = json.load(sys.stdin)
    json.dump(execute_payload(payload), sys.stdout, default=str)
    return None


if __name__ == "__main__":
    main()
