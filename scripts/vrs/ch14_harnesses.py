#!/usr/bin/env python3
"""Write the Challenge 14 (core::convert::num) harness crates for the native
Rust frontend, one directory per harness, each with a main.rs.

NonZero conversions: the pairs listed in the challenge
(`impl_nonzero_int_from_nonzero_int!` and `impl_nonzero_int_try_from_nonzero_int!`).
A harness takes an arbitrary `NonZero<S>` (a nondet value assumed nonzero) and
calls the public `From`/`TryFrom` impl of core. `from_*`: the result holds the
same value. `try_*`: `Ok` exactly when the value is in range of the target,
and then holds the same value. `try_*_fail`: the value is assumed out of range
and `unwrap()` must panic (not generated where every value fits on the 64-bit
target, e.g. `u32` to `usize`: the assumption would be infeasible).

Float to int: `f32::to_int_unchecked::<T>` and `f64::to_int_unchecked::<T>`
(the `FloatToInt` impls) on an input that is not NaN, not infinite and whose
truncation is representable in `T`; the result must equal `x as T`.
`*_fail` crates violate one precondition (NaN, infinity, below or above the
range) and must read FAILED. `f16` and `f128` are not supported by the frontend and are not
generated.

No code is copied from core.

usage: ch14_harnesses.py <output directory>
"""
import sys
from pathlib import Path

U = ["u8", "u16", "u32", "u64", "u128", "usize"]
S = ["i8", "i16", "i32", "i64", "i128", "isize"]
BITS = {"u8": 8, "u16": 16, "u32": 32, "u64": 64, "u128": 128, "usize": 64,
        "i8": 8, "i16": 16, "i32": 32, "i64": 64, "i128": 128, "isize": 64}

# (source, [targets]) as listed in doc/src/challenges/0014-convert-num.md.
FROM = [
    ("u8", ["u16", "u32", "u64", "u128", "usize"]), ("u16", ["u32", "u64", "u128", "usize"]),
    ("u32", ["u64", "u128"]), ("u64", ["u128"]),
    ("i8", ["i16", "i32", "i64", "i128", "isize"]), ("i16", ["i32", "i64", "i128", "isize"]),
    ("i32", ["i64", "i128"]), ("i64", ["i128"]),
    ("u8", ["i16", "i32", "i64", "i128", "isize"]), ("u16", ["i32", "i64", "i128"]),
    ("u32", ["i64", "i128"]), ("u64", ["i128"]),
]
TRY = [
    ("u16", ["u8"]), ("u32", ["u8", "u16", "usize"]), ("u64", ["u8", "u16", "u32", "usize"]),
    ("u128", ["u8", "u16", "u32", "u64", "usize"]), ("usize", ["u8", "u16", "u32", "u64", "u128"]),
    ("i16", ["i8"]), ("i32", ["i8", "i16", "isize"]), ("i64", ["i8", "i16", "i32", "isize"]),
    ("i128", ["i8", "i16", "i32", "i64", "isize"]), ("isize", ["i8", "i16", "i32", "i64", "i128"]),
    ("u8", ["i8"]), ("u16", ["i8", "i16", "isize"]), ("u32", ["i8", "i16", "i32", "isize"]),
    ("u64", ["i8", "i16", "i32", "i64", "isize"]),
    ("u128", ["i8", "i16", "i32", "i64", "i128", "isize"]),
    ("usize", ["i8", "i16", "i32", "i64", "i128", "isize"]),
]
for src in ["i8", "i16", "i32", "i64", "i128", "isize"]:
    TRY.append((src, ["u8", "u16", "u32", "u64", "u128", "usize"]))

def nz_src(t):
    return f"""#![allow(unused_comparisons)]
use std::num::NonZero;
fn any_nz() -> NonZero<{t}> {{
    let x = esbmc::any_{t}();
    esbmc::assume(x != 0);
    NonZero::new(x).unwrap()
}}
"""


def always_fits(s, t):
    """True when every value of s is in range of t on the 64-bit target."""
    lo = lambda x: -(2 ** (BITS[x] - 1)) if x.startswith("i") else 0
    hi = lambda x: 2 ** (BITS[x] - 1) - 1 if x.startswith("i") else 2 ** BITS[x] - 1
    return lo(t) <= lo(s) and hi(s) <= hi(t)


def from_crate(s, t):
    return nz_src(s) + f"""fn main() {{
    let small = any_nz();
    let big = NonZero::<{t}>::from(small);
    assert!(big.get() == small.get() as {t});
}}
"""


FIT = """    let v = small.get();
    let c = v as {t};
    let fits = (c as {s}) == v && ((c < 0) == (v < 0));
"""


def try_crate(s, t):
    return nz_src(s) + f"""fn main() {{
    let small = any_nz();
{FIT.format(s=s, t=t)}    match NonZero::<{t}>::try_from(small) {{
        Ok(n) => {{
            assert!(fits);
            assert!(n.get() == c);
        }}
        Err(_) => assert!(!fits),
    }}
}}
"""


def try_fail_crate(s, t):
    return nz_src(s) + f"""fn main() {{
    let small = any_nz();
{FIT.format(s=s, t=t)}    esbmc::assume(!fits);
    let _ = NonZero::<{t}>::try_from(small).unwrap();
}}
"""


def float_bounds(f, t):
    """Return (lower, upper) conditions on `x` for trunc(x) to be in range of t."""
    b = BITS[t]
    if t.startswith("u"):
        lo = "x > -1.0"
        hi_exp = b
    else:
        lo = f"x > -{2 ** (b - 1) + 1}.0" if b <= 16 else f"x >= -{2 ** (b - 1)}.0"
        hi_exp = b - 1
    fmax_exp = 128 if f == "f32" else 1024
    hi = f"x < {2 ** hi_exp}.0" if hi_exp < fmax_exp else "true"
    return lo, hi


def float_crate(f, t, drop=None):
    lo, hi = float_bounds(f, t)
    conds = {"lo": lo, "hi": hi, "nan": "!x.is_nan()", "inf": "x.is_finite()"}
    kept = [c for k, c in conds.items() if k != drop]
    # The range bounds are ordered comparisons, which already exclude NaN and
    # the infinities: dropping that assumption alone leaves the precondition
    # intact (the first run read SUCCESSFUL, a harness error). The crate
    # instead assumes the violation.
    if drop == "nan":
        kept = ["x.is_nan()"]
    elif drop == "inf":
        kept = ["x.is_infinite()"]
    assume = "\n".join(f"    esbmc::assume({c});" for c in kept if c != "true")
    return f"""fn main() {{
    let x = esbmc::any_{f}();
{assume}
    let r: {t} = unsafe {{ x.to_int_unchecked::<{t}>() }};
    assert!(r == x as {t});
}}
"""


def build():
    cases = {}
    for s, ts in FROM:
        for t in ts:
            cases[f"from_{s}_{t}"] = from_crate(s, t)
    for s, ts in TRY:
        for t in ts:
            cases[f"try_{s}_{t}"] = try_crate(s, t)
            if not always_fits(s, t):
                cases[f"try_{s}_{t}_fail"] = try_fail_crate(s, t)
    for f in ("f32", "f64"):
        for t in U + S:
            cases[f"float_{f}_{t}"] = float_crate(f, t)
            for drop in ("nan", "inf", "lo", "hi"):
                if drop == "hi" and float_bounds(f, t)[1] == "true":
                    continue
                cases[f"float_{f}_{t}_no{drop}_fail"] = float_crate(f, t, drop)
    return cases


def main():
    out = Path(sys.argv[1])
    for name, body in build().items():
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "main.rs").write_text(body)


if __name__ == "__main__":
    main()
