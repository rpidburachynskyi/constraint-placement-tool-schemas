"""BFCL's own AST checker without its model registry.

bfcl_eval.eval_checker.ast_eval.ast_checker imports bfcl_eval.constants.model_config, which imports every vendor SDK.
The checker only needs MODEL_CONFIG_MAPPING[...].underscore_to_dot, so a stub with underscore_to_dot=False is put in
its place: the runner maps sanitised tool names back to the BFCL names itself.
"""

from __future__ import annotations

import collections
import sys
import types

_stub = types.ModuleType("bfcl_eval.constants.model_config")
_stub.MODEL_CONFIG_MAPPING = collections.defaultdict(lambda: types.SimpleNamespace(underscore_to_dot=False))
sys.modules.setdefault("bfcl_eval.constants.model_config", _stub)

from bfcl_eval.constants.enums import Language  # noqa: E402
from bfcl_eval.eval_checker.ast_eval.ast_checker import ast_checker, standardize_string  # noqa: E402

MODEL_STUB = "stub"


def check(functions: list[dict], output: list[dict], ground_truth: list[dict], category: str) -> dict:
    """functions: the original BFCL (Gorilla-dialect) functions; output: [{name: {arg: value}}]."""
    return ast_checker(functions, output, ground_truth, Language.PYTHON, category, MODEL_STUB)


__all__ = ["check", "standardize_string"]
