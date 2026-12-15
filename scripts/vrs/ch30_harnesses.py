#!/usr/bin/env python3
"""Write the Challenge 30 (integer logarithms) harness crates for the native
Rust frontend, one directory per harness, each with a main.rs.

Public `ilog2`/`ilog10`/`checked_ilog*` harnesses call core directly.
The internal helpers are `pub(in crate::num)`, so their six arithmetic
functions and the wrappers over them are copied verbatim from
library/core/src/num/imp/int_log10.rs of a verify-rust-std checkout (the commit
is the ledger's). Edits: `pub(in crate::num)` becomes `pub`, `crate::hint`
becomes `core::hint`, and `use std::num::NonZero` replaces `crate::num::NonZero`.

usage: ch30_harnesses.py <verify-rust-std checkout> <output directory>
"""
import sys
from pathlib import Path
import subprocess

SPEC = '''
const P10: [u128; 39] = [
    1, 10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000, 10000000000, 100000000000, 1000000000000, 10000000000000, 100000000000000, 1000000000000000, 10000000000000000, 100000000000000000, 1000000000000000000, 10000000000000000000, 100000000000000000000, 1000000000000000000000, 10000000000000000000000, 100000000000000000000000, 1000000000000000000000000, 10000000000000000000000000, 100000000000000000000000000, 1000000000000000000000000000, 10000000000000000000000000000, 100000000000000000000000000000, 1000000000000000000000000000000, 10000000000000000000000000000000, 100000000000000000000000000000000, 1000000000000000000000000000000000, 10000000000000000000000000000000000, 100000000000000000000000000000000000, 1000000000000000000000000000000000000, 10000000000000000000000000000000000000, 100000000000000000000000000000000000000,
];
fn is_ilog(value: u128, base: u128, log: u32) -> bool {
    if base == 10 {
        (log as usize) < 39
            && P10[log as usize] <= value
            && (log == 38 || value < P10[log as usize + 1])
    } else {
        log < 128 && (1u128 << log) <= value && (log == 127 || value < (1u128 << (log + 1)))
    }
}
'''

def main():
    vrs, out = Path(sys.argv[1]), Path(sys.argv[2])
    source = subprocess.check_output(
        ["git", "-C", str(vrs), "show", "HEAD:library/core/src/num/imp/int_log10.rs"],
        text=True)
    start = source.index("// 0 < val <= u8::MAX")
    end = source.index("macro_rules! define_unsigned_ilog10")
    helpers = source[start:end]
    wrappers = (
        source[end:]
        .replace("pub(in crate::num) ", "pub ")
        .replace("crate::hint", "core::hint")
    )
    wrappers = wrappers[: wrappers.index("/// Instantiate this panic logic")]
    cases = {}
    for ty in ["u8", "u16", "u32", "u64", "u128", "i8", "i16", "i32", "i64", "i128"]:
        for base, name in ((2, "ilog2"), (10, "ilog10")):
            cases[f"{name}_{ty}"] = SPEC + f"""
fn main() {{
    let x = esbmc::any_{ty}();
    esbmc::assume(x > 0);
    let r = x.{name}();
    assert!(is_ilog(x as u128, {base}, r));
    assert!(x.checked_{name}() == Some(r));
}}
"""
            cases[f"{name}_{ty}_nonpos"] = f"""
fn main() {{
    let x = esbmc::any_{ty}();
    esbmc::assume(x <= 0);
    assert!(x.checked_{name}().is_none());
}}
"""
            cases[f"{name}_{ty}_panic_fail"] = f"""
fn main() {{
    let x = esbmc::any_{ty}();
    esbmc::assume(x <= 0);
    let _ = x.{name}();
}}
"""
    for name, ty, bound in (
        ("u8_impl", "u8", None), ("less_than_5", "u32", "100_000"),
        ("u16_impl", "u16", None), ("u32_impl", "u32", None),
        ("u64_impl", "u64", None), ("u128_impl", "u128", None)):
        assume = "x > 0" if bound is None else f"x > 0 && x < {bound}"
        cases[f"check_{name}"] = SPEC + helpers + f"""
fn main() {{
    let x = esbmc::any_{ty}();
    esbmc::assume({assume});
    assert!(is_ilog(x as u128, 10, {name}(x)));
}}
"""
    for ty in ["u8", "u16", "u32", "u64", "u128", "usize"]:
        cases[f"check_wrap_{ty}"] = (
            "use std::num::NonZero;\n" + SPEC + helpers + wrappers + f"""
fn main() {{
    let x = esbmc::any_{ty}();
    esbmc::assume(x > 0);
    let r = {ty}(NonZero::new(x).unwrap());
    assert!(is_ilog(x as u128, 10, r));
}}
""")
    for ty in ["i8", "i16", "i32", "i64", "i128"]:
        cases[f"check_wrap_{ty}"] = (
            "use std::num::NonZero;\n" + SPEC + helpers + wrappers + f"""
fn main() {{
    let x = esbmc::any_{ty}();
    match {ty}(x) {{
        Some(log) => assert!(x > 0 && is_ilog(x as u128, 10, log)),
        None => assert!(x <= 0),
    }}
}}
""")
    for name, text in cases.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "main.rs").write_text(text)


main()
