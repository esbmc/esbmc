#!/usr/bin/env python3
"""Write the Challenge 12 (NonZero) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

The harnesses mirror `mod verify` of library/core/src/num/nonzero.rs in
verify-rust-std: they call the public `NonZero<T>` methods of core. Kani's
`kani::any::<NonZero<T>>()` becomes `nz()` (a nondet nonzero value) and each
`#[ensures]` contract becomes an assertion against the primitive integer
method or a wider-integer computation. `<name>_fail` harnesses violate a
precondition or a panic condition and must read FAILED.

usage: ch12_harnesses.py <output directory>
"""
import sys
from pathlib import Path

UNSIGNED = ["u8", "u16", "u32", "u64", "u128", "usize"]
SIGNED = ["i8", "i16", "i32", "i64", "i128", "isize"]
BITS = {"u8": 8, "u16": 16, "u32": 32, "u64": 64, "u128": 128, "usize": 64,
        "i8": 8, "i16": 16, "i32": 32, "i64": 64, "i128": 128, "isize": 64}


BITWISE = "#![feature(nonzero_bitwise)]\n"
OPS = "#![feature(nonzero_ops)]\n"
FROM_MUT = "#![feature(nonzero_from_mut)]\n"


def prelude(t):
    return f"""use std::num::NonZero;
fn nz() -> NonZero<{t}> {{
    let x = esbmc::any_{t}();
    esbmc::assume(x != 0);
    NonZero::new(x).unwrap()
}}
"""


def main_fn(body):
    return "fn main() {\n" + "".join("    " + line + "\n" for line in body.strip("\n").split("\n")) + "}\n"


def mul_spec(t, op):
    wide = "i128" if t.startswith("i") else "u128"
    return f"""
    let r = a.{op}(b);
    match a.get().{op}(b.get()) {{
        Some(p) => {{
            assert!(r.is_some());
            assert!(r.unwrap().get() == p);
        }}
        None => assert!(r.is_none()),
    }}
""", wide


def build():
    c = {}
    for t in UNSIGNED + SIGNED:
        signed = t.startswith("i")
        bits = BITS[t]
        p = prelude(t)
        c[f"new_{t}"] = p + main_fn(f"""
let x = esbmc::any_{t}();
match NonZero::<{t}>::new(x) {{
    Some(n) => {{
        assert!(x != 0);
        assert!(n.get() == x);
    }}
    None => assert!(x == 0),
}}""")
        c[f"new_unchecked_{t}"] = p + main_fn(f"""
let x = esbmc::any_{t}();
esbmc::assume(x != 0);
let n = unsafe {{ NonZero::<{t}>::new_unchecked(x) }};
assert!(n.get() == x);""")
        c[f"new_unchecked_{t}_fail"] = p + main_fn(f"""
let x = esbmc::any_{t}();
let n = unsafe {{ NonZero::<{t}>::new_unchecked(x) }};
assert!(n.get() == x);""")
        c[f"cmp_{t}"] = p + main_fn("""
let x = nz();
let y = nz();
if x < y {
    assert!(x.cmp(&y) == std::cmp::Ordering::Less);
} else if x > y {
    assert!(x.cmp(&y) == std::cmp::Ordering::Greater);
} else {
    assert!(x.cmp(&y) == std::cmp::Ordering::Equal);
}""")
        c[f"max_{t}"] = p + main_fn("""
let x = nz();
let y = nz();
let r = x.max(y);
if x > y {
    assert!(r == x);
} else {
    assert!(r == y);
}""")
        c[f"min_{t}"] = p + main_fn("""
let x = nz();
let y = nz();
let r = x.min(y);
if x < y {
    assert!(r == x);
} else {
    assert!(r == y);
}""")
        c[f"clamp_{t}"] = p + main_fn("""
let x = nz();
let lo = nz();
let hi = nz();
esbmc::assume(lo <= hi);
let r = x.clamp(lo, hi);
if x < lo {
    assert!(r == lo);
} else if x > hi {
    assert!(r == hi);
} else {
    assert!(r == x);
}""")
        c[f"clamp_{t}_fail"] = p + main_fn("""
let x = nz();
let lo = nz();
let hi = nz();
esbmc::assume(lo > hi);
let _ = x.clamp(lo, hi);""")
        c[f"from_mut_{t}"] = FROM_MUT + p + main_fn(f"""
let mut x = esbmc::any_{t}();
let orig = x;
match NonZero::<{t}>::from_mut(&mut x) {{
    Some(n) => {{
        assert!(orig != 0);
        assert!(n.get() == orig);
    }}
    None => assert!(orig == 0),
}}""")
        c[f"from_mut_unchecked_{t}"] = FROM_MUT + p + main_fn(f"""
let mut x = esbmc::any_{t}();
esbmc::assume(x != 0);
let orig = x;
let n = unsafe {{ NonZero::<{t}>::from_mut_unchecked(&mut x) }};
assert!(n.get() == orig);""")
        c[f"from_mut_unchecked_{t}_fail"] = FROM_MUT + p + main_fn(f"""
let mut x = esbmc::any_{t}();
let _ = unsafe {{ NonZero::<{t}>::from_mut_unchecked(&mut x) }};""")
        for suffix, result in (("", "if orig == 0 { 0 } else { new.get() }"),
                               ("_fail", "orig")):
            c[f"from_mut_write_{t}{suffix}"] = FROM_MUT + p + main_fn(f"""
let mut x = esbmc::any_{t}();
let orig = x;
let new = nz();
if let Some(n) = NonZero::<{t}>::from_mut(&mut x) {{
    *n = new;
}}
assert!(x == {result});""")

        body, wide = mul_spec(t, "checked_mul")
        wide_check = ""
        if bits <= 64:
            wide_check = f"""
    let w = (a.get() as {wide}) * (b.get() as {wide});
    let fits = w >= ({t}::MIN as {wide}) && w <= ({t}::MAX as {wide});
    assert!(r.is_some() == fits);
"""
        c[f"checked_mul_{t}"] = p + main_fn(f"""
let a = nz();
let b = nz();
{body}{wide_check}""".replace("\n    ", "\n"))
        c[f"saturating_mul_{t}"] = p + main_fn(f"""
let a = nz();
let b = nz();
let r = a.saturating_mul(b);
match a.get().checked_mul(b.get()) {{
    Some(p) => assert!(r.get() == p),
    None => {{
        let neg = {"(a.get() < 0) != (b.get() < 0)" if signed else "false"};
        assert!(r.get() == if neg {{ {t}::MIN }} else {{ {t}::MAX }});
    }}
}}""")
        c[f"unchecked_mul_{t}"] = OPS + p + main_fn("""
let a = nz();
let b = nz();
esbmc::assume(a.get().checked_mul(b.get()).is_some());
let r = unsafe { a.unchecked_mul(b) };
assert!(r.get() == a.get().wrapping_mul(b.get()));""")
        c[f"unchecked_mul_{t}_fail"] = OPS + p + main_fn("""
let a = nz();
let b = nz();
let _ = unsafe { a.unchecked_mul(b) };""")
        c[f"checked_pow_{t}"] = p + main_fn("""
let a = nz();
let e = esbmc::any_u32();
let r = a.checked_pow(e);
match a.get().checked_pow(e) {
    Some(p) => {
        assert!(r.is_some());
        assert!(r.unwrap().get() == p);
    }
    None => assert!(r.is_none()),
}""")
        c[f"saturating_pow_{t}"] = p + main_fn(f"""
let a = nz();
let e = esbmc::any_u32();
let r = a.saturating_pow(e);
match a.get().checked_pow(e) {{
    Some(p) => assert!(r.get() == p),
    None => {{
        let neg = {"a.get() < 0 && e % 2 == 1" if signed else "false"};
        assert!(r.get() == if neg {{ {t}::MIN }} else {{ {t}::MAX }});
    }}
}}""")
        c[f"count_ones_{t}"] = p + main_fn(f"""
let a = nz();
let r = a.count_ones();
assert!(r.get() == a.get().count_ones());
assert!(r.get() >= 1 && r.get() <= {bits});""")
        for m in ("swap_bytes", "reverse_bits", "to_be", "to_le"):
            c[f"{m}_{t}"] = BITWISE + p + main_fn(f"""
let a = nz();
let r = a.{m}();
assert!(r.get() == a.get().{m}());""")
        for m in ("from_be", "from_le"):
            c[f"{m}_{t}"] = BITWISE + p + main_fn(f"""
let a = nz();
let r = NonZero::<{t}>::{m}(a);
assert!(r.get() == {t}::{m}(a.get()));""")
        for m in ("rotate_left", "rotate_right"):
            c[f"{m}_{t}"] = BITWISE + p + main_fn(f"""
let a = nz();
let n = esbmc::any_u32();
let r = a.{m}(n);
assert!(r.get() == a.get().{m}(n));""")
        c[f"bitor_both_{t}"] = p + main_fn("""
let a = nz();
let b = nz();
let r = a | b;
assert!(r.get() == (a.get() | b.get()));
assert!(r.get() != 0);""")
        c[f"bitor_rhs_{t}"] = p + main_fn(f"""
let a = nz();
let b = esbmc::any_{t}();
let r = a | b;
assert!(r.get() == (a.get() | b));
assert!(r.get() != 0);""")
        c[f"bitor_lhs_{t}"] = p + main_fn(f"""
let a = esbmc::any_{t}();
let b = nz();
let r = a | b;
assert!(r.get() == (a | b.get()));
assert!(r.get() != 0);""")

        if not signed:
            c[f"unchecked_add_{t}"] = OPS + p + main_fn(f"""
let a = nz();
let y = esbmc::any_{t}();
esbmc::assume(a.get().checked_add(y).is_some());
let r = unsafe {{ a.unchecked_add(y) }};
assert!(r.get() == a.get() + y);""")
            c[f"unchecked_add_{t}_fail"] = OPS + p + main_fn(f"""
let a = nz();
let y = esbmc::any_{t}();
let _ = unsafe {{ a.unchecked_add(y) }};""")
            c[f"checked_add_{t}"] = p + main_fn(f"""
let a = nz();
let y = esbmc::any_{t}();
let r = a.checked_add(y);
match a.get().checked_add(y) {{
    Some(s) => {{
        assert!(r.is_some());
        assert!(r.unwrap().get() == s);
    }}
    None => assert!(r.is_none()),
}}""")
            c[f"saturating_add_{t}"] = p + main_fn(f"""
let a = nz();
let y = esbmc::any_{t}();
assert!(a.saturating_add(y).get() == a.get().saturating_add(y));""")
            c[f"checked_next_power_of_two_{t}"] = p + main_fn(f"""
let a = nz();
match a.checked_next_power_of_two() {{
    Some(r) => {{
        let r = r.get();
        assert!(r.is_power_of_two());
        assert!(r >= a.get());
        assert!(r / 2 < a.get());
    }}
    None => assert!(a.get() > (1 as {t}) << {bits - 1}),
}}""")
            c[f"midpoint_{t}"] = p + main_fn("""
let a = nz();
let b = nz();
let (x, y) = (a.get(), b.get());
assert!(a.midpoint(b).get() == (x & y) + ((x ^ y) >> 1));""")
        else:
            c[f"neg_{t}"] = p + main_fn(f"""
let a = nz();
esbmc::assume(a.get() != {t}::MIN);
let r = -a;
assert!(r.get() == -a.get());
assert!(r.get() != 0);""")
            c[f"neg_{t}_fail"] = p + main_fn(f"""
let a = nz();
esbmc::assume(a.get() == {t}::MIN);
let _ = -a;""")
            c[f"checked_neg_{t}"] = p + main_fn("""
let a = nz();
match a.get().checked_neg() {
    Some(p) => assert!(a.checked_neg().unwrap().get() == p),
    None => assert!(a.checked_neg().is_none()),
}""")
            c[f"overflowing_neg_{t}"] = p + main_fn(f"""
let a = nz();
let (r, o) = a.overflowing_neg();
assert!(r.get() == a.get().wrapping_neg());
assert!(o == (a.get() == {t}::MIN));""")
            c[f"wrapping_neg_{t}"] = p + main_fn("""
let a = nz();
assert!(a.wrapping_neg().get() == a.get().wrapping_neg());""")
            c[f"abs_{t}"] = p + main_fn(f"""
let a = nz();
esbmc::assume(a.get() != {t}::MIN);
let r = a.abs();
assert!(r.get() == a.get().abs());
assert!(r.get() > 0);""")
            c[f"abs_{t}_fail"] = p + main_fn(f"""
let a = nz();
esbmc::assume(a.get() == {t}::MIN);
let _ = a.abs();""")
            c[f"checked_abs_{t}"] = p + main_fn("""
let a = nz();
match a.get().checked_abs() {
    Some(p) => assert!(a.checked_abs().unwrap().get() == p),
    None => assert!(a.checked_abs().is_none()),
}""")
            c[f"overflowing_abs_{t}"] = p + main_fn(f"""
let a = nz();
let (r, o) = a.overflowing_abs();
assert!(r.get() == a.get().wrapping_abs());
assert!(o == (a.get() == {t}::MIN));""")
            c[f"saturating_abs_{t}"] = p + main_fn("""
let a = nz();
assert!(a.saturating_abs().get() == a.get().saturating_abs());""")
            c[f"wrapping_abs_{t}"] = p + main_fn("""
let a = nz();
assert!(a.wrapping_abs().get() == a.get().wrapping_abs());""")
            c[f"unsigned_abs_{t}"] = p + main_fn("""
let a = nz();
assert!(a.unsigned_abs().get() == a.get().unsigned_abs());""")
    for t in ("u8", "u16", "u32", "u64", "usize"):
        c[f"isqrt_{t}"] = prelude(t) + main_fn("""
let a = nz();
let x = a.get() as u128;
let r = a.isqrt().get() as u128;
assert!(r * r <= x);
assert!((r + 1) * (r + 1) > x);""")
    return c


def intervals(t):
    if t.startswith("i"):
        return [("small", "-10", "10"), ("large_pos", f"{t}::MAX - 1000", f"{t}::MAX"),
                ("large_neg", f"{t}::MIN + 1", f"{t}::MIN + 1000"),
                ("edge_pos", f"{t}::MAX / 2", f"{t}::MAX"), ("edge_neg", f"{t}::MIN + 1", f"{t}::MIN / 2")]
    return [("small", "1", "10"), ("large", f"{t}::MAX - 1000", f"{t}::MAX"),
            ("edge", f"{t}::MAX / 2", f"{t}::MAX")]


def interval_cases(c):
    """Interval variants of the multiplications over the 32-bit and wider types,
    as the Kani harnesses use them: the full-domain product does not finish."""
    for t in ("u32", "u64", "u128", "usize", "i32", "i64", "i128", "isize"):
        signed = t.startswith("i")
        for kind, lo, hi in intervals(t):
            ivals = f"""
let x = esbmc::any_{t}();
let y = esbmc::any_{t}();
esbmc::assume(x != 0 && x >= {lo} && x <= {hi});
esbmc::assume(y != 0 && y >= {lo} && y <= {hi});
let a = NonZero::new(x).unwrap();
let b = NonZero::new(y).unwrap();
"""
            c[f"checked_mul_{t}_{kind}"] = prelude(t) + main_fn(ivals + """
let r = a.checked_mul(b);
match x.checked_mul(y) {
    Some(p) => {
        assert!(r.is_some());
        assert!(r.unwrap().get() == p);
    }
    None => assert!(r.is_none()),
}""")
            neg = "(x < 0) != (y < 0)" if signed else "false"
            c[f"saturating_mul_{t}_{kind}"] = prelude(t) + main_fn(ivals + f"""
let r = a.saturating_mul(b);
match x.checked_mul(y) {{
    Some(p) => assert!(r.get() == p),
    None => assert!(r.get() == if {neg} {{ {t}::MIN }} else {{ {t}::MAX }}),
}}""")
            small = "-10" if signed else "1"
            c[f"unchecked_mul_{t}_{kind}"] = OPS + prelude(t) + main_fn(f"""
let x = esbmc::any_{t}();
let y = esbmc::any_{t}();
esbmc::assume(x != 0 && x >= {lo} && x <= {hi});
esbmc::assume(y != 0 && y >= {small} && y <= 10);
esbmc::assume(x.checked_mul(y).is_some());
let r = unsafe {{ NonZero::new(x).unwrap().unchecked_mul(NonZero::new(y).unwrap()) }};
assert!(r.get() == x * y);""")


def main():
    out = Path(sys.argv[1])
    cases = build()
    interval_cases(cases)
    for name, text in cases.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "main.rs").write_text(text)


main()
