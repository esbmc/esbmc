#!/usr/bin/env python3
"""Write the Challenge 10 (`String`) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

A harness builds a `String`, calls a function the challenge lists and states the
result in safe Rust. Family `ascii` has 3 nondeterministic ASCII chars, `wide`
is "a\\u{e9}\\u{20ac}" (chars of 1, 2 and 3 bytes) with a nondeterministic
index at a char boundary, `surrogate` is a lone UTF-16 surrogate; `_even` and
`_odd` give the address of the UTF-16 bytes that parity. alloc's
own MIR runs, except for `from_utf16{le,be}{,_lossy}`, whose bodies are copies in
src/rust-frontend/runtime.rs, as rustc exports none. The challenge asks for unbounded strings for most
functions and every crate here is bounded, so no result solves it. The harnesses
are not Kani's: "expected" is the verdict the documentation gives. A directory
name ending in `_fail` states a wrong property and must read FAILED.

usage: ch10_harnesses.py <output directory>
"""
import sys
from pathlib import Path

CRATES = {}
FEATURES = {"remove_matches": "string_remove_matches"}
for f in ("from_utf16le", "from_utf16be", "from_utf16le_lossy", "from_utf16be_lossy"):
    FEATURES[f] = "str_from_utf16_endian"
ASCII = """    let a: [u8; 3] = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(a[0] < 128 && a[1] < 128 && a[2] < 128);
    let mut s = String::new();
    s.push(a[0] as char);
    s.push(a[1] as char);
    s.push(a[2] as char);
"""
WIDE = '    let mut s = String::from("a\\u{e9}\\u{20ac}");\n'


def pair(name, fam, setup, good, bad):
    feat = FEATURES.get(name)
    head = (f"#![feature({feat})]\n" if feat else "") + "#![allow(unused_mut)]\nfn main() {\n"
    CRATES[f"{name}_{fam}"] = head + setup + "    " + good + "\n}\n"
    CRATES[f"{name}_{fam}_fail"] = head + setup + "    " + bad + "\n}\n"


def ascii_(name, act, good, bad):
    pair(name, "ascii", ASCII + act, good, bad)


def wide(name, act, good, bad):
    pair(name, "wide", WIDE + act, good, bad)


IDX = "    let i = esbmc::any_usize();\n    esbmc::assume(i < 3);\n"
WI = "    let i = esbmc::any_usize();\n    esbmc::assume(i == 0 || i == 1 || i == 3);\n"
ascii_("pop", "    let c = s.pop();\n", "assert!(c == Some(a[2] as char) && s.len() == 2);",
       "assert!(c == Some(a[1] as char));")
wide("pop", "    let c = s.pop();\n", "assert!(c == Some('\\u{20ac}') && s.len() == 3);",
     "assert!(s.len() == 5);")
ascii_("remove", IDX + "    let c = s.remove(i);\n",
       "assert!(c == a[i] as char && s.len() == 2 && (i == 2 || s.as_bytes()[i] == a[i + 1]));",
       "assert!(c == a[0] as char);")
wide("remove", WI + "    let c = s.remove(i);\n",
     "assert!(s.len() == 6 - c.len_utf8() && (i != 1 || c == '\\u{e9}'));",
     "assert!(s.len() == 5);")
ascii_("remove_matches", "    s.remove_matches('x');\n",
       "assert!(s.len() <= 3 && (a[0] == b'x' || s.as_bytes()[0] == a[0]));",
       "assert!(s.len() == 3);")
wide("remove_matches", "    s.remove_matches('\\u{e9}');\n",
     "assert!(s.len() == 4 && s.as_bytes()[0] == b'a' && s.as_bytes()[1] == 0xe2);",
     "assert!(s.len() == 6);")
ascii_("retain", "    s.retain(|c| c != 'x');\n",
       "assert!(s.len() <= 3 && (a[0] == b'x' || s.as_bytes()[0] == a[0]));",
       "assert!(s.len() == 3);")
wide("retain", "    s.retain(|c| c != '\\u{e9}');\n",
     "assert!(s.len() == 4 && s.as_bytes()[0] == b'a' && s.as_bytes()[1] == 0xe2);",
     "assert!(s.len() == 6);")
ascii_("insert", IDX + "    s.insert(i, '\\u{e9}');\n",
       "assert!(s.len() == 5 && s.as_bytes()[i] == 0xc3 && s.as_bytes()[i + 2] == a[i]);",
       "assert!(s.len() == 4);")
wide("insert", WI + "    s.insert(i, 'z');\n", "assert!(s.len() == 7 && s.as_bytes()[i] == b'z');",
     "assert!(s.as_bytes()[0] == b'a');")
ascii_("insert_str", IDX + "    s.insert_str(i, \"zw\");\n",
       "assert!(s.len() == 5 && s.as_bytes()[i + 1] == b'w' && s.as_bytes()[i + 2] == a[i]);",
       "assert!(s.as_bytes()[i] == a[i]);")
wide("insert_str", WI + "    s.insert_str(i, \"\\u{e9}z\");\n",
     "assert!(s.len() == 9 && s.as_bytes()[i] == 0xc3);", "assert!(s.len() == 8);")
ascii_("split_off", IDX + "    let t = s.split_off(i);\n",
       "assert!(s.len() == i && t.len() == 3 - i && t.as_bytes()[0] == a[i]);",
       "assert!(t.len() == 2);")
wide("split_off", WI + "    let t = s.split_off(i);\n",
     "assert!(s.len() == i && t.len() == 6 - i && (i != 1 || t.as_bytes()[0] == 0xc3));",
     "assert!(t.len() == 5);")
ascii_("drain", IDX + "    let c = s.drain(..i + 1).next();\n",
       "assert!(c == Some(a[0] as char) && s.len() == 2 - i);", "assert!(s.len() == 2);")
wide("drain", "    let c = s.drain(1..3).next();\n",
     "assert!(c == Some('\\u{e9}') && s.len() == 4 && s.as_bytes()[1] == 0xe2);",
     "assert!(s.len() == 3);")
ascii_(
    "replace_range", IDX + "    s.replace_range(i..i + 1, \"zw\");\n",
    "assert!(s.len() == 4 && s.as_bytes()[i] == b'z' && (i == 2 || s.as_bytes()[i + 2] == a[i + 1]));",
    "assert!(s.len() == 3);")
wide("replace_range", "    s.replace_range(1..3, \"zwy\");\n",
     "assert!(s.len() == 7 && s.as_bytes()[1] == b'z' && s.as_bytes()[4] == 0xe2);",
     "assert!(s.len() == 6);")
ascii_("into_boxed_str", "    let b = s.into_boxed_str();\n",
       "assert!(b.len() == 3 && b.as_bytes()[2] == a[2]);", "assert!(b.as_bytes()[2] == a[0]);")
wide("into_boxed_str", "    let b = s.into_boxed_str();\n",
     "assert!(b.len() == 6 && b.as_bytes()[5] == 0xac);", "assert!(b.len() == 5);")
ascii_("leak", "    let b = s.leak();\n", "assert!(b.len() == 3 && b.as_bytes()[2] == a[2]);",
       "assert!(b.as_bytes()[2] == a[0]);")
wide("leak", "    let b = s.leak();\n", "assert!(b.len() == 6 && b.as_bytes()[5] == 0xac);",
     "assert!(b.len() == 5);")
for end, lo in (("le", 0), ("be", 1)):
    BYTES = (
        "    let b: [u8; 4] = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];\n"
        f"    esbmc::assume(b[{1 - lo}] == 0 && b[{lo}] < 128 && b[{3 - lo}] == 0 && b[{2 + lo}] < 128);\n"
    )
    pair(f"from_utf16{end}", "ascii", BYTES + f"    let s = String::from_utf16{end}(&b);\n",
         f"assert!(s.is_ok_and(|s| s.len() == 2 && s.as_bytes()[0] == b[{lo}]));",
         f"assert!(s.is_ok_and(|s| s.as_bytes()[1] == b[{lo}]));")
    pair(f"from_utf16{end}_lossy", "ascii",
         BYTES + f"    let s = String::from_utf16{end}_lossy(&b);\n",
         f"assert!(s.len() == 2 && s.as_bytes()[0] == b[{lo}]);",
         f"assert!(s.as_bytes()[1] == b[{lo}]);")
    SUR = "    let b: [u8; 4] = " + ("[0x00, 0xd8, 0x41, 0x00]"
                                     if end == "le" else "[0xd8, 0x00, 0x00, 0x41]") + ";\n"
    pair(f"from_utf16{end}", "surrogate", SUR + f"    let s = String::from_utf16{end}(&b);\n",
         "assert!(s.is_err());", "assert!(s.is_ok());")
    pair(f"from_utf16{end}_lossy", "surrogate",
         SUR + f"    let s = String::from_utf16{end}_lossy(&b);\n",
         "assert!(s.len() == 4 && s.as_bytes()[3] == b'A');", "assert!(s.len() == 3);")

# `align_to` branches on the parity of the address, which a [u8; 4] leaves open. Here it is even or odd.
for parity, start in (("even", 0), ("odd", 1)):
    for fam, init in (("surrogate", "0x00, 0xd8, 0x41, 0x00"), ("ascii", "c, 0, 0x41, 0x00")):
        SETUP = ("    #[repr(align(2))]\n    struct Aligned([u8; 6]);\n"
                 "    let c = esbmc::any_u8();\n    esbmc::assume(c < 128);\n"
                 f"    let a = Aligned([{'0, ' * start}{init}{', 0' * (2 - start)}]);\n"
                 f"    let b = &a.0[{start}..{start + 4}];\n")
        strict, lossy = (("s.is_err()",
                          "s.len() == 4 && s.as_bytes()[3] == b'A'") if fam == "surrogate" else
                         ("s.is_ok_and(|s| s.len() == 2 && s.as_bytes()[0] == c)",
                          "s.len() == 2 && s.as_bytes()[0] == c"))
        pair("from_utf16le", f"{fam}_{parity}", SETUP + "    let s = String::from_utf16le(b);\n",
             f"assert!({strict});", f"assert!(!{strict});")
        pair("from_utf16le_lossy", f"{fam}_{parity}",
             SETUP + "    let s = String::from_utf16le_lossy(b);\n", f"assert!({lossy});",
             "assert!(s.len() == 3);")

if len(sys.argv) != 2:
    sys.exit(__doc__)
for crate, source in CRATES.items():
    directory = Path(sys.argv[1]) / crate
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "main.rs").write_text(source, encoding="utf-8")
print(f"{len(CRATES)} crates")
