#!/usr/bin/env python3
"""Write the Challenge 28 (`flt2dec`) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

rustc exports no MIR for the digit generators or for `digits_to_dec_str` and
`digits_to_exp_str`, which are neither generic nor inline, so the frontend cannot
lower them from core. Each crate has copies of `bignum.rs`, `diy_float.rs`,
`fmt.rs` and `flt2dec/` of library/core/src/num/imp at the pinned verify-rust-std
commit. The edits:
  * inner attributes (`#![..]`) are dropped, and `f16` with its `cfg`;
  * paths: `crate::num::imp::X` and `crate::X` name the copy or core;
  * `impl UseCloned` and the 8-bit bignum of the tests are dropped (unstable, unused);
  * `digits_to_dec_str`, `digits_to_exp_str` and `estimate_max_buf_len` are `pub`;
  * `FloatExt`, whose impls use private constants of core, is a trait with only
    `integer_decode`, the same body with the constants written out, and `classify`.
A copy is not the standard library.

`any_*`: the six functions of `flt2dec/mod.rs`, for digit buffers of every length, every
float and every argument, and an array of at most 8 parts, of which they use 6. The
`to_*` functions take the digit generator as a closure. Here it returns any digits that
its contract allows, as in verify-rust-std#760, so these harnesses assume what the
generators must prove: the first digit is not `0`, and `format_exact` returns no digit
iff the exponent is at most `limit`.

`grisu_*` and `dragon_*`: the generators themselves. A `_const` crate runs one float
and a `_u8` crate every float from 1.0 to 255.0, so both are bounded evidence.
`_f32` and `_f64` crates take every finite float but 0. `format_exact` has a buffer of 5
bytes, `format_shortest` one of 17, the least that it accepts.

A `_limit` crate runs one float with any `limit`.

In a `_fail` crate the copy has an edit that passes an uninitialised element to an
`assume_init` method: a bound raised by one, or an element not written. It must read
FAILED.

usage: ch28_harnesses.py <library/core/src/num/imp> <output directory>
"""
import re
import sys
from pathlib import Path

TRAITS = """\
pub trait FloatExt: Copy {
    fn integer_decode(self) -> (u64, i16, i8);
    fn classify(self) -> core::num::FpCategory;
}
macro_rules! float_ext {
    ($t:ty, $int:ty, $sig:expr, $bias:expr) => {
        impl FloatExt for $t {
            fn integer_decode(self) -> (u64, i16, i8) {
                let bits = self.to_bits();
                let sign: i8 = if bits >> (<$int>::BITS - 1) == 0 { 1 } else { -1 };
                let sig_mask: $int = (1 << $sig) - 1;
                let exp_mask: $int = (<$int>::MAX >> 1) & !sig_mask;
                let mut exponent: i16 = ((bits & exp_mask) >> $sig) as i16;
                let mantissa = if exponent == 0 {
                    (bits & sig_mask) << 1
                } else {
                    (bits & sig_mask) | (1 << $sig)
                };
                exponent -= ($bias + $sig) as i16;
                (mantissa.into(), exponent, sign)
            }
            fn classify(self) -> core::num::FpCategory {
                self.classify()
            }
        }
    };
}
float_ext!(f32, u32, 23, 127);
float_ext!(f64, u64, 52, 1023);
"""

# A slice of any length from `low`, whose bytes are not initialised.
BUFFER = """\
fn buffer(low: usize) -> &'static mut [MaybeUninit<u8>] {
    let n = esbmc::any_usize();
    esbmc::assume(n >= low && n <= isize::MAX as usize);
    if n == 0 {
        return &mut [];
    }
    unsafe {
        let layout = Layout::from_size_align_unchecked(n, 1);
        std::slice::from_raw_parts_mut(alloc(layout) as *mut MaybeUninit<u8>, n)
    }
}

fn length(low: usize) -> usize {
    let n = esbmc::any_usize();
    esbmc::assume(n >= low && n <= 8);
    n
}

// Digits of any number, the first of which is any but `0`. The others are zeroed: no
// function of `flt2dec/mod.rs` reads them.
fn digits() -> &'static [u8] {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= isize::MAX as usize);
    let first = esbmc::any_u8();
    esbmc::assume(first > b'0' && first <= b'9');
    unsafe {
        let p = alloc_zeroed(Layout::from_size_align_unchecked(n, 1));
        *p = first;
        std::slice::from_raw_parts(p, n)
    }
}

fn sign() -> Sign {
    if esbmc::any_bool() { Sign::Minus } else { Sign::MinusPlus }
}
"""

# The contract of a digit generator, for the closures.
SHORTEST = "|_, _| (digits(), esbmc::any_i16())"
EXACT = """|_, _, limit| {
        let exp = esbmc::any_i16();
        if exp <= limit { (&[], exp) } else { (digits(), exp) }
    }"""

MAIN = {
    "digits_to_dec_str":
    """\
    let parts = digits_to_dec_str(digits(), esbmc::any_i16(), esbmc::any_usize(), PARTS4);
    assert!(parts.len() >= 2 && parts.len() <= 4);
""",
    "digits_to_exp_str":
    """\
    let parts = digits_to_exp_str(
        digits(), esbmc::any_i16(), esbmc::any_usize(), esbmc::any_bool(), PARTS6);
    assert!(parts.len() >= 3 && parts.len() <= 6);
""",
    "to_shortest_str":
    f"""\
    let r = to_shortest_str(
        {SHORTEST}, esbmc::any_FLOAT(), sign(), esbmc::any_usize(), buffer(17), PARTS4);
    assert!(r.sign.len() <= 1 && r.parts.len() >= 1 && r.parts.len() <= 4);
""",
    "to_shortest_exp_str":
    f"""\
    let bounds = (esbmc::any_i16(), esbmc::any_i16());
    esbmc::assume(bounds.0 <= bounds.1);
    let r = to_shortest_exp_str(
        {SHORTEST}, esbmc::any_FLOAT(), sign(), bounds, esbmc::any_bool(), buffer(17), PARTS6);
    assert!(r.sign.len() <= 1 && r.parts.len() >= 1 && r.parts.len() <= 6);
""",
    # `limit` is `i16::MIN` here, which the exponent of no float reaches.
    "to_exact_exp_str":
    """\
    let (v, frac_digits, buf) = (esbmc::any_FLOAT(), esbmc::any_usize(), buffer(0));
    if let FullDecoded::Finite(d) = decode(v).1 {
        let maxlen = estimate_max_buf_len(d.exp);
        esbmc::assume(buf.len() >= if frac_digits < maxlen { frac_digits + 1 } else { maxlen });
    }
    let r = to_exact_exp_str(
        |_, _, _| (digits(), esbmc::any_i16()),
        v, sign(), frac_digits, esbmc::any_bool(), buf, PARTS6);
    assert!(r.sign.len() <= 1 && r.parts.len() >= 1 && r.parts.len() <= 6);
""",
    "to_exact_fixed_str":
    f"""\
    let (v, buf) = (esbmc::any_FLOAT(), buffer(0));
    if let FullDecoded::Finite(d) = decode(v).1 {{
        esbmc::assume(buf.len() >= estimate_max_buf_len(d.exp));
    }}
    let r = to_exact_fixed_str({EXACT}, v, sign(), esbmc::any_usize(), buf, PARTS4);
    assert!(r.sign.len() <= 1 && r.parts.len() >= 1 && r.parts.len() <= 4);
""",
}
# The parts, of which there must be this many.
PARTS = re.compile(r"PARTS(\d)")
GENERIC = [name for name in MAIN if name.startswith("to_")]

# The edit of the copy: a bound raised, or a part not written.
BROKEN = {
    "digits_to_dec_str": ("parts[..3].assume_init_ref()", "parts[..4].assume_init_ref()"),
    "digits_to_exp_str": ("parts[n + 1] = MaybeUninit::new(Part::Num(exp as u16));", ""),
}
for _name in GENERIC:
    BROKEN[_name] = ("parts[..1].assume_init_ref()", "parts[..2].assume_init_ref()")

# The `format_exact` ones leave the last digit unwritten.
BROKEN_GENERATORS = {
    "grisu_shortest_opt": ("buf[..i].assume_init_mut()", "buf[..i + 1].assume_init_mut()"),
    "grisu_exact_opt": ("if i == len {", "if i + 1 == len {"),
    "dragon_shortest": ("buf[..i].assume_init_ref()", "buf[..i + 1].assume_init_ref()"),
    "dragon_exact": ("for i in 0..len {", "for i in 0..len - 1 {"),
}

CHECK = """\
    assert!(digits.len() > 0 && digits.len() <= LENGTH && digits[0] > b'0' && digits[0] <= b'9');
"""

# name: (path, buffer length, call, whether it returns an Option)
GENERATORS = {
    "grisu_shortest_opt": ("grisu::format_shortest_opt", 17, "(&d, &mut buf)", True),
    "grisu_shortest": ("grisu::format_shortest", 17, "(&d, &mut buf)", False),
    "grisu_exact_opt": ("grisu::format_exact_opt", 5, "(&d, &mut buf, i16::MIN)", True),
    "grisu_exact": ("grisu::format_exact", 5, "(&d, &mut buf, i16::MIN)", False),
    "dragon_shortest": ("dragon::format_shortest", 17, "(&d, &mut buf)", False),
    "dragon_exact": ("dragon::format_exact", 5, "(&d, &mut buf, i16::MIN)", False),
}
INPUTS = {
    "const_0p1f64": "0.1f64",
    "const_1e23f64": "1e23f64",
    "const_maxf64": "f64::MAX",
    "const_minf64": "f64::from_bits(1)",
    "const_9p5f32": "9.5f32",
    "u8": None,
    "f32": None,
    "f64": None,
}


def edit(text):
    text = re.sub(r"^#!\[[^\]]*?\]\n", "", text, flags=re.M | re.S)
    text = re.sub(r"^#\[cfg\(target_has_reliable_f16\)\]\nimpl .*?^}\n",
                  "",
                  text,
                  flags=re.M | re.S)
    text = re.sub(r"^ +impl crate::clone::UseCloned for \$name \{\}\n", "", text, flags=re.M)
    text = re.sub(r"^// this one is used for testing only\..*\Z", "", text, flags=re.M | re.S)
    text = text.replace("crate::num::imp::FloatExt", "crate::traits::FloatExt")
    text = text.replace("crate::num::imp::", "copy::")
    text = re.sub(r"\bcrate::(?!traits)", "core::", text)
    text = text.replace("copy::", "crate::")
    return re.sub(r"^fn (digits_to_(?:dec|exp)_str|estimate_max_buf_len)",
                  r"pub fn \1",
                  text,
                  flags=re.M)


def library(root):
    read = {
        name: edit((root / f"{name}.rs").read_text())
        for name in ("bignum", "diy_float", "fmt", "flt2dec/mod", "flt2dec/decoder",
                     "flt2dec/estimator", "flt2dec/strategy/dragon", "flt2dec/strategy/grisu")
    }
    top = read["flt2dec/mod"]
    for name in ("decoder", "estimator", "strategy/dragon", "strategy/grisu"):
        module = name.rsplit("/", maxsplit=1)[-1]
        declaration = f"pub mod {module};"
        assert top.count(declaration) == 1
        top = top.replace(declaration, f"pub mod {module} {{\n{read[f'flt2dec/{name}']}}}")
    parts = [f"mod {m} {{\n{read[m]}}}\n" for m in ("bignum", "diy_float", "fmt")]
    return "".join(parts) + f"mod traits {{\n{TRAITS}}}\nmod flt2dec {{\n{top}}}\n"


def replace(text, old, new):
    assert old in text, old
    return text.replace(old, new)


def generator(name, value, limit=False):
    path, length, args, optional = GENERATORS[name]
    if value == "u8":
        start = "    let x = esbmc::any_u8();\n    esbmc::assume(x > 0);\n    let x = x as f32;\n"
    elif value in ("f32", "f64"):
        start = (f"    let x = esbmc::any_{value}();\n"
                 "    esbmc::assume(x.is_finite() && x != 0.0);\n")
    else:
        start = f"    let x = {INPUTS[value]};\n"
    check = CHECK.replace("LENGTH", str(length))
    if limit:
        args = args.replace("i16::MIN", "limit")
        start += "    let limit = esbmc::any_i16();\n"
        check = check.replace("digits.len() > 0 &&", "digits.len() == 0 ||")
    body = (f"{start}    let FullDecoded::Finite(d) = decode(x).1 else {{ panic!() }};\n"
            f"    let mut buf = [MaybeUninit::<u8>::uninit(); {length}];\n")
    if optional:
        body += (f"    if let Some((digits, _)) = {path}{args} {{\n"
                 f"    {check}    }}\n")
    else:
        body += f"    let (digits, _) = {path}{args};\n{check}"
    return ("use flt2dec::strategy::{dragon, grisu};\nuse flt2dec::{decode, FullDecoded};\n"
            f"use std::mem::MaybeUninit;\n\nfn main() {{\n{body}}}\n")


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    copy = library(root)

    def crate(name, source, text):
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "main.rs").write_text(f"#![allow(unused)]\n{text}\n{source}")

    for name, body in MAIN.items():
        for float_type in ("f32", "f64") if name in GENERIC else ("", ):
            source = (
                "use flt2dec::*;\nuse fmt::Part;\nuse std::alloc::{alloc, alloc_zeroed, Layout};\n"
                f"use std::mem::MaybeUninit;\n\n{BUFFER}\nfn main() {{\n"
                "    let mut array = [MaybeUninit::<Part>::uninit(); 8];\n"
                f"{PARTS.sub(r'&mut array[..length(\1)]', body).replace('FLOAT', float_type)}}}\n")
            harness = f"any_{name}" + (f"_{float_type}" if float_type else "")
            crate(harness, source, copy)
            crate(f"{harness}_fail", source, replace(copy, *BROKEN[name]))
    for name in GENERATORS:
        for value in INPUTS:
            crate(f"{name}_{value}", generator(name, value), copy)
    for name in ("grisu_exact_opt", "grisu_exact", "dragon_exact"):
        for value in ("const_0p1f64", "const_9p5f32"):
            crate(f"{name}_limit_{value}", generator(name, value, limit=True), copy)
    for name, change in BROKEN_GENERATORS.items():
        for value in ("const_1e23f64", "u8", "f32", "f64"):
            crate(f"{name}_{value}_fail", generator(name, value), replace(copy, *change))
    print(f"{len(list(out.iterdir()))} crates")


main()
