"""Constant-annotation helpers used by parser orchestration."""

from __future__ import annotations

import ast
import base64
import math

__all__ = [
    "add_type_annotation",
    "annotate_constant_node",
    "encode_bytes",
    "tag_bignum_constants",
    "tag_nonfinite_floats",
]

# json.dump writes a non-finite float as the bare token Infinity/-Infinity/NaN,
# which is not valid JSON, so the C++ reader rejects the file the parser just
# wrote. Move the value to a string tag and null the number (#7545).
#
# Every non-finite float a Constant carries is tagged, whatever its key. An
# allow-list of key names would miss `n`, the deprecated `Constant.value` alias
# ast2json still emits on Python <= 3.13 -- one bare `Infinity` anywhere in the
# file is enough to make the whole AST unreadable.

# Python ints are arbitrary precision; the JSON wire format used by the C++
# frontend stores them as numbers, which nlohmann::json silently truncates to
# double once they exceed uint64.
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1


def _fits_int64(v: int) -> bool:
    return _INT64_MIN <= v <= _INT64_MAX


def _is_usub_unaryop(node: object) -> bool:
    return (isinstance(node, dict) and node.get("_type") == "UnaryOp"
            and isinstance(node.get("op"), dict) and node["op"].get("_type") == "USub")


def _fold_int64_min(node: dict) -> bool:
    """Fold -2**63 into one literal; negating the wrapped operand gives +2**63 under --ir."""
    operand = node["operand"]
    if operand.get("_type") != "Constant" or not isinstance(operand.get("value"), int):
        return False
    if operand["value"] != 2**63:
        return False
    del node["op"], node["operand"]
    node.update(_type="Constant", value=-2**63, kind=None)
    return True


def _tag_bignum_constants(node: object, in_usub_operand: bool = False) -> None:
    if isinstance(node, dict):
        if node.get("_type") == "Constant":
            v = node.get("value")
            if isinstance(v, int) and not isinstance(v, bool):
                effective = -v if in_usub_operand else v
                if not _fits_int64(effective):
                    node["_bigint"] = str(v)
                    node["value"] = None
            return
        is_usub = _is_usub_unaryop(node)
        if is_usub and _fold_int64_min(node):
            return
        for k, v in node.items():
            _tag_bignum_constants(v, in_usub_operand=(is_usub and k == "operand"))
    elif isinstance(node, list):
        for v in node:
            _tag_bignum_constants(v)


def _spell_nonfinite(v: float) -> str:
    if math.isnan(v):
        return "nan"
    return "inf" if v > 0 else "-inf"


def _tag_nonfinite_floats(node: object) -> None:
    if isinstance(node, dict):
        # Gated on Constant like _tag_bignum_constants: only a literal carries a
        # raw non-finite float, and a value a later pass computes should not be
        # rewritten silently.
        if node.get("_type") == "Constant":
            for key, v in list(node.items()):
                if isinstance(v, float) and not math.isfinite(v):
                    node[key] = None
                    node[f"{key}_nonfinite"] = _spell_nonfinite(v)
        for v in node.values():
            _tag_nonfinite_floats(v)
    elif isinstance(node, list):
        for v in node:
            _tag_nonfinite_floats(v)


def tag_nonfinite_floats(node: object) -> None:
    """Public façade for non-finite float tagging in AST-JSON dictionaries."""
    _tag_nonfinite_floats(node)


def encode_bytes(value: bytes) -> str:
    """Encode raw bytes as ASCII base64 for JSON transport."""
    return base64.b64encode(value).decode("ascii")


def annotate_constant_node(value_node: ast.AST) -> None:
    """Attach ESBMC-specific type metadata to supported Constant nodes."""
    if not isinstance(value_node, ast.Constant):
        return

    if isinstance(value_node.value, str):
        value_node.esbmc_type_annotation = "str"
    elif isinstance(value_node.value, bytes):
        value_node.esbmc_type_annotation = "bytes"
        value_node.encoded_bytes = encode_bytes(value_node.value)
    elif isinstance(value_node.value, complex):
        value_node.esbmc_type_annotation = "complex"
        value_node.real_value = value_node.value.real
        value_node.imag_value = value_node.value.imag


def add_type_annotation(node: ast.Assign) -> None:
    """Propagate annotation to assignment RHS constant values."""
    annotate_constant_node(node.value)


def tag_bignum_constants(node: object) -> None:
    """Public façade for bigint tagging in AST-JSON dictionaries."""
    _tag_bignum_constants(node)
