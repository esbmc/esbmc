#!/usr/bin/env python3
"""Write native-frontend harness crates for reads of an invalid enum tag that is
a niche of the payload (esbmc#13509, esbmc#13508), part of the behaviour "producing an
invalid value", which most verify-rust-std challenges exclude.

Each crate writes nondeterministic bits over an enum and reads its discriminant
alone, in one way. OUT/<name>/main.rs assumes that the bits are in the range of
rustc's tag and must read SUCCESSFUL; OUT/<name>_fail/main.rs does not and must
read FAILED. Every assertion holds for all bits, so only the undefined behaviour
fails.

usage: niche_tag_harnesses.py OUT
"""
import os
import sys

# Type, the integer that holds its tag, an initial value, the pattern of the
# variant with data, the bits of a readable tag, those of the other variants.
TYPES = {
    "char": ("Option<char>", "u32", "Some('a')", "Some(_)", "x <= 0x10FFFF || x == 0xFFFF_FFFF",
             "x == 0xFFFF_FFFF"),
    "nested": ("Option<Option<char>>", "u32", "Some(Some('a'))", "Some(_)",
               "x <= 0x10FFFF || x >= 0xFFFF_FFFE", "x == 0xFFFF_FFFE"),
    "variants": ("Token", "u32", "Token::Letter('a')", "Token::Letter(_)", "x <= 0x110001",
                 "x == 0x110000 || x == 0x110001"),
    "gap": ("Option<Gap>", "u8", "Some(Gap::Low)", "Some(_)", "x <= 5", "x == 0"),
    "ordering":
    ("Option<Ordering>", "i8", "Some(Ordering::Less)", "Some(_)", "x >= -2 && x <= 1", "x == -2"),
    "bool": ("Option<bool>", "u8", "Some(true)", "Some(_)", "x <= 2", "x == 2"),
    "nested_bool":
    ("Option<Option<bool>>", "u8", "Some(Some(true))", "Some(_)", "x <= 2 || x == 255", "x == 255"),
    "struct_bool": ("Option<Flag>", "u8", "Some(Flag { on: true })", "Some(_)", "x <= 2", "x == 2"),
    "control_flow": ("ControlFlow<bool>", "u8", "ControlFlow::Break(true)", "ControlFlow::Break(_)",
                     "x <= 2", "x == 2"),
}

LOCAL = ("let mut v: {t} = {init};\n    unsafe {{ *(&raw mut v as *mut {bits}) = x }};\n"
         "    let data = {read};")
READS = {
    "name":
    LOCAL.replace("{read}", "matches!(v, {data})"),
    "reference":
    LOCAL.replace("{read}", "by_reference(&v)"),
    "mem_discriminant":
    LOCAL.replace("{read}", "discriminant(&v) == discriminant(&{init})"),
    "pointer":
    "let p = &raw const x as *const {t};\n    let data = unsafe {{ matches!(*p, {data}) }};",
    "tuple_field":
    "let mut v: ({t}, {bits}) = ({init}, x);\n"
    "    unsafe {{ *(&raw mut v.0 as *mut {bits}) = x }};\n    let data = matches!(v.0, {data});",
    "array_element":
    "let mut v: [{t}; 3] = [{init}; 3];\n    let k = esbmc::any_usize();\n"
    "    esbmc::assume(k < 3);\n    unsafe {{ *(&raw mut v[k] as *mut {bits}) = x }};\n"
    "    let data = matches!(v[k], {data});",
    "box":
    "let mut v: Box<{t}> = Box::new({init});\n"
    "    unsafe {{ *(&raw mut *v as *mut {bits}) = x }};\n    let data = matches!(*v, {data});",
}

CRATE = """#![allow(unused)]
use std::cmp::Ordering;
use std::mem::discriminant;
use std::ops::ControlFlow;

#[derive(Clone, Copy)]
enum Token {{
    Letter(char),
    Space,
    End,
}}
#[repr(u8)]
#[derive(Clone, Copy)]
enum Gap {{
    Low = 1,
    High = 5,
}}

#[derive(Clone, Copy)]
struct Flag {{
    on: bool,
}}

fn by_reference(v: &{t}) -> bool {{
    matches!(v, {data})
}}

fn main() {{
    let x: {bits} = esbmc::any_{bits}();
{assume}    {body}
    assert!(data != ({other}));
}}
"""


def main():
    """Write every crate below the directory given on the command line."""
    for kind, (t, bits, init, data, valid, other) in TYPES.items():
        for route, read in READS.items():
            body = read.format(t=t, bits=bits, init=init, data=data)
            for suffix, assume in (("", f"    esbmc::assume({valid});\n"), ("_fail", "")):
                path = os.path.join(sys.argv[1], f"tag_{route}_{kind}{suffix}")
                os.makedirs(path, exist_ok=True)
                with open(os.path.join(path, "main.rs"), "w", encoding="utf-8") as out:
                    out.write(
                        CRATE.format(t=t,
                                     bits=bits,
                                     data=data,
                                     assume=assume,
                                     body=body,
                                     other=other))


if __name__ == "__main__":
    main()
