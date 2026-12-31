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
import re
import subprocess

POWERS_OF_TEN = "    " + ", ".join(str(10**i) for i in range(39)) + ','
SPEC = '''
const P10: [u128; 39] = [
''' + POWERS_OF_TEN + '''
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
        ["git", "-C", str(vrs), "show", "HEAD:library/core/src/num/imp/int_log10.rs"], text=True)
    start = source.index("// 0 < val <= u8::MAX")
    end = source.index("macro_rules! define_unsigned_ilog10")
    helpers = source[start:end]
    wrappers = (source[end:].replace("pub(in crate::num) ",
                                     "pub ").replace("crate::hint", "core::hint"))
    wrappers = wrappers[:wrappers.index("/// Instantiate this panic logic")]
    cases = {}
    for ty in [
            "u8", "u16", "u32", "u64", "u128", "usize", "i8", "i16", "i32", "i64", "i128", "isize"
    ]:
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
    for ty in ["u8", "u16", "u32", "u64", "u128", "usize"]:
        for base, name in ((2, "ilog2"), (10, "ilog10")):
            cases[f"nonzero_{name}_{ty}"] = ("use std::num::NonZero;\n" + SPEC + f"""
fn main() {{
    let x = esbmc::any_{ty}();
    esbmc::assume(x > 0);
    let r = NonZero::new(x).unwrap().{name}();
    assert!(is_ilog(x as u128, {base}, r));
    assert!(r == x.{name}());
}}
""")
    impls = (("u8_impl", "u8", None), ("less_than_5", "u32", "100_000"), ("u16_impl", "u16", None),
             ("u32_impl", "u32", None), ("u64_impl", "u64", None), ("u128_impl", "u128", None))
    for name, ty, bound in impls:
        assume = "x > 0" if bound is None else f"x > 0 && x < {bound}"
        cases[f"check_{name}"] = SPEC + helpers + f"""
fn main() {{
    let x = esbmc::any_{ty}();
    esbmc::assume({assume});
    assert!(is_ilog(x as u128, 10, {name}(x)));
}}
"""
    for ty in ["u8", "u16", "u32", "u64", "u128", "usize"]:
        cases[f"check_wrap_{ty}"] = ("use std::num::NonZero;\n" + SPEC + helpers + wrappers + f"""
fn main() {{
    let x = esbmc::any_{ty}();
    esbmc::assume(x > 0);
    let r = {ty}(NonZero::new(x).unwrap());
    assert!(is_ilog(x as u128, 10, r));
}}
""")
    # The `usize` wrapper selects its implementation by `target_pointer_width`.
    # The module aliases `usize` to the fixed-width type and keeps the branch
    # of the wrapper for that width, so the verbatim body is checked with a
    # 16- or 32-bit `usize`.
    body = wrappers[wrappers.index("pub const fn usize("):]
    body = body[:body.index("\n}\n") + 3]
    cfg = r'    #\[cfg\(target_pointer_width = "(\d+)"\)\]\n    let impl_fn = (\w+);\n\n?'
    for width, impl_fn in re.findall(cfg, body):
        if width == "64":
            continue
        kept = re.sub(cfg, "", body)
        kept = kept.replace("    // SAFETY", f"    let impl_fn = {impl_fn};\n\n    // SAFETY", 1)
        cases[f"check_wrap_usize_{width}"] = ("use std::num::NonZero;\n" + SPEC + helpers + wrappers + f"""
mod w{width} {{
    use super::*;
    type usize = u{width};
    {kept.replace("const fn", "fn")}
}}
fn main() {{
    let x = esbmc::any_u{width}();
    esbmc::assume(x > 0);
    let r = w{width}::usize(NonZero::new(x).unwrap());
    assert!(is_ilog(x as u128, 10, r));
}}
""")
    for ty in ["i8", "i16", "i32", "i64", "i128"]:
        cases[f"check_wrap_{ty}"] = ("use std::num::NonZero;\n" + SPEC + helpers + wrappers + f"""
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
