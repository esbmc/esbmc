#!/usr/bin/env python3
"""Write the Challenge 11 (numeric primitive methods) harness crates for the
native Rust frontend, one directory per harness, each with a main.rs.

Part 1: `unchecked_add`, `unchecked_sub`, `unchecked_mul`, `unchecked_shl`,
`unchecked_shr` on the ten integer types and `unchecked_neg` on the five signed
ones. A pass crate assumes the documented precondition (no overflow; a shift
amount below the bit width; an operand other than `MIN` for `unchecked_neg`),
calls the method and asserts the result against a specification that does not
call the method: the arithmetic is redone in `i128` (up to 64 bits), or with the
checked operators (128 bits), and a shift is redone with the `<<`/`>>` operator.
For `unchecked_mul` above 16 bits the result is compared with `wrapping_mul`:
equating two different multiplier circuits (a 32 or 64-bit product against a
wider one) does not finish in 120 s under either solver. The property the
challenge asks for, no overflow and no undefined behaviour, is the method's own
precondition check and is unaffected.
A `_fail` crate assumes the precondition is violated and must read FAILED.

Part 2: `wrapping_shl` and `wrapping_shr` on any value and any shift amount
(result checked against the `<<`/`>>` operator on the amount masked to the bit
width), `widening_mul` and `carrying_mul` on `u8` to `u64` (the pair is checked
against the exact product in `u128`).

Part 3 (`to_int_unchecked`) is in `ch14_harnesses.py`; `f16` and `f128` are not
supported by the frontend.

No code is copied from core. These are not Kani's contracts: CBMC and Kani were
not run on them, so "expected" is the challenge text's verdict.

usage: ch11_harnesses.py <output directory>
"""
import sys
from pathlib import Path

U = ["u8", "u16", "u32", "u64", "u128"]
S = ["i8", "i16", "i32", "i64", "i128"]
BITS = {"u8": 8, "u16": 16, "u32": 32, "u64": 64, "u128": 128,
        "i8": 8, "i16": 16, "i32": 32, "i64": 64, "i128": 128}

OPS = {"add": "+", "sub": "-", "mul": "*"}


def wide(t):
    return BITS[t] <= 64


def arith(op, t, fail):
    sym = OPS[op]
    if fail:
        return f"""fn main() {{
    let a = esbmc::any_{t}();
    let b = esbmc::any_{t}();
    esbmc::assume(a.overflowing_{op}(b).1);
    let _ = unsafe {{ a.unchecked_{op}(b) }};
}}
"""
    if op == "mul" and BITS[t] > 16:
        spec = f"    assert!(r == a.wrapping_{op}(b));\n"
    elif wide(t):
        spec = f"    assert!(r as i128 == a as i128 {sym} b as i128);\n"
    else:
        spec = f"    assert!(Some(r) == a.checked_{op}(b));\n"
    return f"""fn main() {{
    let a = esbmc::any_{t}();
    let b = esbmc::any_{t}();
    esbmc::assume(!a.overflowing_{op}(b).1);
    let r = unsafe {{ a.unchecked_{op}(b) }};
{spec}}}
"""


def shift(dirn, t, fail):
    sym = "<<" if dirn == "shl" else ">>"
    b = BITS[t]
    if fail:
        return f"""fn main() {{
    let a = esbmc::any_{t}();
    let s = esbmc::any_u32();
    esbmc::assume(s >= {b});
    let _ = unsafe {{ a.unchecked_{dirn}(s) }};
}}
"""
    return f"""fn main() {{
    let a = esbmc::any_{t}();
    let s = esbmc::any_u32();
    esbmc::assume(s < {b});
    let r = unsafe {{ a.unchecked_{dirn}(s) }};
    assert!(r == a {sym} s);
}}
"""


def neg(t, fail):
    if fail:
        return f"""fn main() {{
    let a = {t}::MIN;
    let _ = unsafe {{ a.unchecked_neg() }};
}}
"""
    return f"""fn main() {{
    let a = esbmc::any_{t}();
    esbmc::assume(a != {t}::MIN);
    let r = unsafe {{ a.unchecked_neg() }};
    assert!(r == 0 - a);
}}
"""


def wrapping_shift(dirn, t):
    sym = "<<" if dirn == "shl" else ">>"
    b = BITS[t]
    return f"""fn main() {{
    let a = esbmc::any_{t}();
    let s = esbmc::any_u32();
    let r = a.wrapping_{dirn}(s);
    assert!(r == a {sym} (s & {b - 1}));
}}
"""


def widening(t):
    b = BITS[t]
    return f"""#![feature(widening_mul)]
fn main() {{
    let a = esbmc::any_{t}();
    let b = esbmc::any_{t}();
    let (lo, hi) = a.widening_mul(b);
    assert!((((hi as u128) << {b}) | lo as u128) == a as u128 * b as u128);
}}
"""


def carrying(t):
    b = BITS[t]
    return f"""#![feature(widening_mul)]
fn main() {{
    let a = esbmc::any_{t}();
    let b = esbmc::any_{t}();
    let c = esbmc::any_{t}();
    let (lo, hi) = a.carrying_mul(b, c);
    assert!((((hi as u128) << {b}) | lo as u128) == a as u128 * b as u128 + c as u128);
}}
"""


def build():
    cases = {}
    for t in U + S:
        for op in OPS:
            cases[f"unchecked_{op}_{t}"] = arith(op, t, False)
            cases[f"unchecked_{op}_{t}_fail"] = arith(op, t, True)
        for d in ("shl", "shr"):
            cases[f"unchecked_{d}_{t}"] = shift(d, t, False)
            cases[f"unchecked_{d}_{t}_fail"] = shift(d, t, True)
            cases[f"wrapping_{d}_{t}"] = wrapping_shift(d, t)
    for t in S:
        cases[f"unchecked_neg_{t}"] = neg(t, False)
        cases[f"unchecked_neg_{t}_fail"] = neg(t, True)
    for t in U[:4]:
        cases[f"widening_mul_{t}"] = widening(t)
        cases[f"carrying_mul_{t}"] = carrying(t)
    return cases


def main():
    out = Path(sys.argv[1])
    for name, body in build().items():
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "main.rs").write_text(body)


if __name__ == "__main__":
    main()
