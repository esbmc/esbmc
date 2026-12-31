#!/usr/bin/env python3
"""Write the Challenge 28 (`core::num::flt2dec`) harness crates.

flt2dec is behind an unstable feature the driver does not admit, so the module
and what it uses (fmt, diy_float, bignum, traits) are copied from
library/core/src/num/imp. A copy is not the standard library. Edits to it:
 - inner attributes and comment lines dropped, files nested as inline modules
 - crate::num::imp::X -> crate::X, other crate:: paths -> core::
 - impls for f16 and the UseCloned impl dropped (unstable)
 - core-private float constants (EXPONENT_MASK, MANTISSA_MASK) written out
 - the bignum test type Big8x3 dropped
 - digits_to_dec_str, digits_to_exp_str, estimate_max_buf_len made pub

The six functions that build strings take any float, sign and precision and a
digit generator that returns any 1 to CAP digits and any exponent, as in
verify-rust-std#760. grisu and dragon run on constants, and on any f32
(*_any_f32). *_inspect also reads the first and last byte of every part.
mut_*_fail makes one assume_init_ref cover an element that nobody wrote. A
crate named *_fail must read FAILED, every other one SUCCESSFUL.

usage: ch28_value_set_harnesses.py <verify-rust-std checkout> <output directory>
"""
import re
import sys
from pathlib import Path

imp = Path(sys.argv[1]) / "library/core/src/num/imp"
out = Path(sys.argv[2])


def load(name):
    s = (imp / name).read_text(encoding="utf-8")
    s = re.sub(r"^#!\[(?:[^\[\]]|\[[^\]]*\])*\]\n", "", s, flags=re.M)
    s = re.sub(r"/\*!.*?\*/", "", s, flags=re.S)
    s = "\n".join(line for line in s.split("\n") if not re.match(r"\s*//", line))
    s = re.sub(r"#\[cfg\(target_has_reliable_f16\)\]\nimpl.*?\n}\n", "", s, flags=re.S)
    s = s.replace("        impl crate::clone::UseCloned for $name {}\n", "")
    s = re.sub(r"#\[doc\(hidden\)\]\npub mod tests \{.*?\n}\n", "", s, flags=re.S)
    s = s.replace("crate::num::imp::", "@@")
    s = s.replace("crate::", "core::").replace("@@", "crate::")
    s = re.sub(r"^fn (digits_to_|estimate_max)", r"pub fn \1", s, flags=re.M)
    return re.sub(r"\n\s*\n+", "\n", s)


traits = load("traits.rs").replace("crate::FloatExt", "crate::traits::FloatExt")
bits = {
    "f32": ("0x7f80_0000", "0x007f_ffff"),
    "f64": ("0x7ff0_0000_0000_0000", "0x000f_ffff_ffff_ffff")
}
head, *impls = re.split(r"(?=^impl Float for )", traits, flags=re.M)
fixed = []
for s in impls:
    e, m = bits[re.match(r"impl Float for (\w+)", s)[1]]
    fixed.append(s.replace("Self::EXPONENT_MASK", e).replace("Self::MANTISSA_MASK", m))
traits = head + "".join(fixed)
f2d = load("flt2dec/mod.rs")
f2d = f2d.replace("super::fmt", "crate::fmt")
for part, src in (("decoder", "decoder.rs"), ("estimator", "estimator.rs")):
    f2d = f2d.replace(
        f"pub mod {part};", "pub mod %s {\n%s}" %
        (part, load("flt2dec/" + src).replace("crate::FloatExt", "crate::traits::FloatExt")))
for part in ("dragon", "grisu"):
    f2d = f2d.replace(
        f"pub mod {part};",
        "pub mod %s {\n%s}" % (part, load(f"flt2dec/strategy/{part}.rs").replace(
            "use flt2dec::", "use crate::flt2dec::")))
COPY = "#![allow(dead_code, unused, non_snake_case)]\n" + "".join(
    "pub mod %s {\n%s}\n" % (n, s)
    for n, s in (("fmt", load("fmt.rs")), ("traits", traits), ("diy_float", load("diy_float.rs")),
                 ("bignum", load("bignum.rs")), ("flt2dec", f2d)))

PRE = '''
use std::mem::MaybeUninit;
use crate::flt2dec::{Decoded, FullDecoded, Sign, MAX_SIG_DIGITS, decode, estimate_max_buf_len};
use crate::flt2dec::{digits_to_dec_str, digits_to_exp_str, to_exact_exp_str, to_exact_fixed_str};
use crate::flt2dec::{to_shortest_exp_str, to_shortest_str};
use crate::flt2dec::strategy::{dragon, grisu};
use crate::fmt::Part;
const CAP: usize = %d;
fn inspect(parts: &[Part<'_>]) {
    let mut i = 0;
    while i < 6 {
        if i < parts.len() {
            if let Part::Copy(b) = parts[i] {
                assert!(b.len() > 0);
                let _x = b[0] ^ b[b.len() - 1];
            }
        }
        i += 1;
    }
}
fn any_sign() -> Sign {
    if esbmc::any_bool() { Sign::Minus } else { Sign::MinusPlus }
}
fn digits<'a>(buf: &'a mut [MaybeUninit<u8>]) -> &'a [u8] {
    let len = esbmc::any_usize();
    esbmc::assume(len >= 1 && len <= CAP && len <= buf.len());
    let mut i = 0;
    while i < CAP {
        if i < len {
            let c = esbmc::any_u8();
            esbmc::assume(c >= b'0' && c <= b'9' && (i > 0 || c > b'0'));
            buf[i] = MaybeUninit::new(c);
        }
        i += 1;
    }
    unsafe { buf[..len].assume_init_ref() }
}
'''
cases = {}


def case(name, body, cap=17, copy=COPY):
    cases[name] = copy + PRE % cap + "fn main() {\n" + body + "}\n"


def string_case(name, call, least, wrong, cap):
    """The crate, its *_inspect form and its *_fail twin."""
    good = call + f"    assert!(PARTS.len() >= {least});\n"
    parts = "r" if name.startswith("digits") else "r.parts"
    case(name, good.replace("PARTS", parts), cap)
    case(f"{name}_inspect", good.replace("PARTS", parts) + f"    inspect({parts});\n", cap)
    case(f"{name}_fail", call + f"    assert!({parts}.len() < {wrong});\n", cap)
    calls[name] = (good.replace("PARTS", parts), cap)


BUF = "    let mut buf = [MaybeUninit::<u8>::uninit(); CAP];\n"
PARTS = "    let mut parts = [const { MaybeUninit::<Part>::uninit() }; 6];\n"
calls = {}
STR = '''    let mut st = [MaybeUninit::<u8>::uninit(); CAP];
    let b = digits(&mut st);
    let n = esbmc::any_usize();
    esbmc::assume(n >= %d && n <= 6);
'''
for kind, lo, least, most, up in (("dec", 4, 2, 4, ""), ("exp", 6, 3, 6, "esbmc::any_bool(), ")):
    string_case(
        f"digits_to_{kind}_str",
        STR % lo + PARTS + f"    let r = digits_to_{kind}_str(b, esbmc::any_i16(), "
        f"esbmc::any_usize(), {up}&mut parts[..n]);\n", least, most, 17)
for t in ("f32", "f64"):
    v = f"    let v = esbmc::any_{t}();\n    let frac = esbmc::any_usize();\n"
    for fn, args, cb in (("to_shortest_str", "v, any_sign(), frac", "|_, b|"),
                         ("to_shortest_exp_str", "v, any_sign(), bounds, esbmc::any_bool()",
                          "|_, b|"), ("to_exact_exp_str", "v, any_sign(), frac, esbmc::any_bool()",
                                      "|_, b, _|"), ("to_exact_fixed_str", "v, any_sign(), frac",
                                                     "|_, b, limit|")):
        pre, cap = "", 17
        if fn == "to_shortest_exp_str":
            pre = ("    let bounds = (esbmc::any_i16(), esbmc::any_i16());\n"
                   "    esbmc::assume(bounds.0 <= bounds.1);\n")
        if fn == "to_exact_exp_str":
            pre = "    esbmc::assume(frac < CAP);\n"
        model = "(digits(b), esbmc::any_i16())"
        if fn == "to_exact_fixed_str":
            cap = 40
            pre = ("    if let (_, FullDecoded::Finite(d)) = decode(v) {\n"
                   "        esbmc::assume(estimate_max_buf_len(d.exp) <= CAP);\n    }\n")
            model = ("{ let e = esbmc::any_i16(); if e <= limit "
                     "{ (unsafe { b[..0].assume_init_ref() }, e) } else { (digits(b), e) } }")
        call = (v + pre + BUF + PARTS +
                f"    let r = {fn}({cb} {model}, {args}, &mut buf, &mut parts);\n")
        string_case(f"{fn}_{t}", call, 1, 2, cap)
# 134 digits is what estimate_max_buf_len gives for the smallest f32.
for name in ("to_exact_fixed_str_f32", "to_exact_exp_str_f32"):
    case(f"{name}_134", calls[name][0], 134)
for name, crate, fn, old, new in (("shortest_nan", "to_shortest_str_f32", "to_shortest_str", "..1]",
                                   "..2]"), ("shortest_zero", "to_shortest_str_f64",
                                             "to_shortest_str", "..2]", "..3]"),
                                  ("shortest_exp_inf", "to_shortest_exp_str_f32",
                                   "to_shortest_exp_str", "..1]", "..2]"),
                                  ("exact_exp_zero", "to_exact_exp_str_f32", "to_exact_exp_str",
                                   "..3]", "..4]"), ("exact_fixed_zero", "to_exact_fixed_str_f32",
                                                     "to_exact_fixed_str", "..2]", "..3]"),
                                  ("dec_3", "digits_to_dec_str", "digits_to_dec_str", "..3]",
                                   "..4]"), ("dec_2", "to_shortest_str_f32", "digits_to_dec_str",
                                             "..2]", "..3]"), ("exp", "to_shortest_exp_str_f32",
                                                               "digits_to_exp_str", "..n + 2]",
                                                               "..n + 3]")):
    at = COPY.index("parts[" + old, COPY.index(f"pub fn {fn}"))
    mutant = COPY[:at] + "parts[" + new + COPY[at + len("parts[" + old):]
    case(f"mut_{name}_fail", *calls[crate], mutant)
VALUES = {
    "one": "1.0f64",
    "tenth": "0.1f64",
    "max": "f64::MAX",
    "min": "5e-324f64",
    "e23": "1e23f64",
    "f32_third": "(1.0f32 / 3.0)"
}
FIN = "    let d = match decode(%s).1 { FullDecoded::Finite(d) => d, _ => panic!() };\n"
for alg, fn in (("grisu", "format_shortest_opt"), ("grisu", "format_exact_opt"),
                ("grisu", "format_shortest"), ("grisu", "format_exact"),
                ("dragon", "format_shortest"), ("dragon", "format_exact")):
    lim = ", -8" if "exact" in fn else ""
    for label, value in VALUES.items():
        body = FIN % value + BUF + f"    let r = {alg}::{fn}(&d, &mut buf{lim});\n"
        if "opt" in fn:
            body += "    let r = match r { Some(r) => r, None => return };\n"
        case(
            f"{alg}_{fn}_{label}", body + "    assert!(r.0.len() <= CAP);\n"
            "    let mut i = 0;\n    while i < r.0.len() {\n"
            "        assert!(r.0[i] >= b'0' && r.0[i] <= b'9');\n        i += 1;\n    }\n")
    case(
        f"{alg}_{fn}_fail",
        FIN % "0.1f64" + BUF + f"    let r = {alg}::{fn}(&d, &mut buf{lim});\n" +
        ("    let r = r.unwrap();\n" if "opt" in fn else "") + "    assert!(r.0[0] != b'1');\n")
    case(
        f"{alg}_{fn}_any_f32", "    let v = esbmc::any_f32();\n"
        "    let d = match decode(v).1 { FullDecoded::Finite(d) => d, _ => return };\n" + BUF +
        f"    let r = {alg}::{fn}(&d, &mut buf{lim});\n" +
        ("    let r = match r { Some(r) => r, None => return };\n" if "opt" in fn else "") +
        "    assert!(r.0.len() <= CAP);\n")
for name, text in cases.items():
    (out / name).mkdir(parents=True, exist_ok=True)
    (out / name / "main.rs").write_text(text, encoding="utf-8")
print(len(cases))
