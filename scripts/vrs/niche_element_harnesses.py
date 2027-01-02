#!/usr/bin/env python3
"""Writes one crate per `Vec` operation and enum without a tag of its own.

The operations are targets of verify-rust-std Challenges 23 and 24. Each crate
holds a `Vec` of 3 nondeterministic elements; a `_fail` crate ends in a false
assertion. Bounded evidence: the challenges require arbitrary length.

Usage: niche_element_harnesses.py OUTPUT_DIR
"""

import pathlib
import sys

TYPES = {
    "ref": ("Option<&'static u16>", "Some(&K[n as usize % 3])"),
    "nonzero": ("Option<core::num::NonZeroU16>", "core::num::NonZeroU16::new(n as u16)"),
    "char": ("Option<char>", "Some(char::from(n))"),
    "enum": ("Option<I>", "Some(I::B(n as u16))"),
    "single": ("Single", "Single::A(n, n as u32)"),
    "single_unit": ("Unit", "Unit::Only"),
    "single_ref": ("Option<SingleRef>", "Some(SingleRef::A(n, &K[n as usize % 3]))"),
    "infallible": ("Result<u8, core::convert::Infallible>", "Ok(n)"),
}
# The value of these types for 0; `None` for the others.
ZERO = {"single": "Single::A(1, 0)", "single_unit": "Unit::Only", "infallible": "Ok(1)"}
# Without `unsafe` code in the crate, ESBMC enlarges the buffer of a type it lays
# out larger than rustc, which hides a wrong layout (esbmc#14665).
UNSAFE = {"single", "single_unit", "single_ref", "infallible"}
READ = "assert!(unsafe { *v.as_ptr().add(2) } == c);"

OPERATIONS = {
    "index": "assert!(v[1] == b);",
    "iter": "let mut k = 0; for x in &v { assert!(*x == [a, b, c][k]); k += 1; }",
    "pop": "assert!(v.pop() == Some(c)); assert!(v.len() == 2 && v[1] == b);",
    "insert": "v.insert(1, c); assert!(v[1] == c && v[2] == b && v[3] == c);",
    "remove": "assert!(v.remove(0) == a); assert!(v[0] == b && v[1] == c);",
    "swap_remove": "assert!(v.swap_remove(0) == a); assert!(v[0] == c && v[1] == b);",
    "append": "let mut w = vec![b]; v.append(&mut w); assert!(v.len() == 4 && v[3] == b);",
    "truncate": "v.truncate(1); assert!(v.len() == 1 && v[0] == a);",
    "collect": "let w: Vec<_> = v.iter().copied().collect(); assert!(w[2] == c);",
    "dedup": "v.dedup(); assert!(v[0] == a);",
    "clone": "let w = v.clone(); assert!(w[1] == b);",
}

CRATE = """#[derive(Clone, Copy, PartialEq)]
#[allow(dead_code)]
enum I {{
    A(u8),
    B(u16),
}}
#[derive(Clone, Copy, PartialEq)]
#[allow(dead_code)]
enum Single {{
    A(u8, u32),
}}
#[derive(Clone, Copy, PartialEq)]
#[allow(dead_code)]
enum Unit {{
    Only,
}}
#[derive(Clone, Copy, PartialEq)]
#[allow(dead_code)]
enum SingleRef {{
    A(u8, &'static u16),
}}
static K: [u16; 3] = [1, 2, 3];
fn make(n: u8) -> {type} {{
    if n == 0 {{ {zero} }} else {{ {value} }}
}}
fn main() {{
    let _ = &K;
    let (a, b, c) = (make(esbmc::any_u8()), make(esbmc::any_u8()), make(esbmc::any_u8()));
    let mut v = vec![a, b, c];
    {read}{operation}
    v.clear();
    assert!(v.len() == {length});
}}
"""


def main():
    output = pathlib.Path(sys.argv[1])
    for type_name, (element, value) in TYPES.items():
        for name, operation in OPERATIONS.items():
            read = f"{READ}\n    " if type_name in UNSAFE else ""
            for suffix, length in (("", 0), ("_fail", 1)):
                crate = output / f"{name}_{type_name}{suffix}"
                crate.mkdir(parents=True, exist_ok=True)
                (crate / "main.rs").write_text(
                    CRATE.format(type=element,
                                 value=value,
                                 zero=ZERO.get(type_name, "None"),
                                 read=read,
                                 operation=operation,
                                 length=length))


if __name__ == "__main__":
    main()
