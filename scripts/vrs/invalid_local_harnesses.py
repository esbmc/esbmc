#!/usr/bin/env python3
"""Write native-frontend harness crates for the behaviour "producing an invalid
value", which most verify-rust-std challenges exclude (esbmc#13323, esbmc#13387,
esbmc#13430, esbmc#13446, esbmc#13361).

Each crate writes nondeterministic bits to a local through a raw pointer, or to
a `MaybeUninit`, and then reads the local by its name in one way. OUT/<name>/
main.rs assumes that the bits are a value of the local's type and must read
SUCCESSFUL; OUT/<name>_fail/main.rs does not and must read FAILED.

usage: invalid_local_harnesses.py OUT
"""
import os
import sys

# Type, the integer that holds its bits, an initial value, the valid bits.
TYPES = {
    "bool": ("bool", "u8", "true", "x <= 1"),
    "tuple_bool": ("(bool,)", "u8", "(true,)", "x <= 1"),
    "char": ("char", "u32", "'a'", "x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF)"),
    "enum": ("Level", "u8", "Level::Low", "x == 1 || x == 2"),
    "option_char": ("Option<char>", "u32", "Some('a')",
                    "x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF) || x == 0xFFFF_FFFF"),
    "nonzero_u8": ("NonZero<u8>", "u8", "NonZero::<u8>::MIN", "x != 0"),
    "nonzero_i32": ("NonZero<i32>", "i32", "NonZero::<i32>::MIN", "x != 0"),
    "nonzero_u64": ("NonZero<u64>", "u64", "NonZero::<u64>::MIN", "x != 0"),
    "struct": ("Wrap", "u32", "Wrap('a')", "x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF)"),
    "nonnull": ("NonNull<u32>", "usize", "NonNull::dangling()", "x != 0"),
    "reference": ("&'static u32", "*const u32", "&GOOD", "!x.is_null() && x.is_aligned()"),
    "option_reference": ("Option<&'static u32>", "*const u32", "Some(&GOOD)", "x.is_aligned()"),
    "dangling": ("&'static u32", "*const u32", "&GOOD", "x == &raw const GOOD"),
    "option_dangling":
    ("Option<&'static u32>", "*const u32", "Some(&GOOD)", "x == &raw const GOOD"),
    "box": ("Box<u32>", "*const u32", "Box::new(1)", "x.addr() != 8"),
    "option_box": ("Option<Box<u32>>", "*const u32", "Some(Box::new(1))", "x.addr() != 8"),
}
# An expression for the bits other than `esbmc::any_<bits>()`.
SOURCES = {
    "reference": "any_pointer()",
    "option_reference": "any_pointer()",
    "dangling": "any_aligned_pointer()",
    "option_dangling": "any_aligned_pointer()",
    "box": "any_box_pointer()",
    "option_box": "any_box_pointer()",
}

# How the invalid bits reach a value, and how it is read.
LOCAL = "let mut v: {t} = {init};\n    unsafe {{ *(&raw mut v as *mut {bits}) = x }};\n    {read}"
READS = {
    "copy":
    LOCAL.replace("{read}", "let _w = v;"),
    "argument":
    LOCAL.replace("{read}", "take(v);"),
    "result":
    "let _w = make(x);",
    "tuple_field":
    "let mut v: ({t}, {bits}) = ({init}, x);\n"
    "    unsafe {{ *(&raw mut v.0 as *mut {bits}) = x }};\n    let _w = v.0;",
    "array_element":
    "let mut v: [{t}; 3] = [{init}; 3];\n    let k = esbmc::any_usize();\n"
    "    esbmc::assume(k < 3);\n"
    "    unsafe {{ *(&raw mut v[k] as *mut {bits}) = x }};\n    let _w = v[k];",
    "whole_array":
    "let mut v: [{t}; 3] = [{init}; 3];\n"
    "    unsafe {{ *(&raw mut v[1] as *mut {bits}) = x }};\n    let _w = v;",
    "closure":
    LOCAL.replace("{read}", "let f = move || take(v);\n    f();"),
    "assume_init":
    "let mut m = MaybeUninit::<{t}>::uninit();\n"
    "    unsafe {{ m.as_mut_ptr().cast::<{bits}>().write(x) }};\n"
    "    let _w = unsafe {{ m.assume_init() }};",
}
# The routes that read a type that is not `Copy` differently, or not at all.
MOVED = {
    "array_element": None,
    "whole_array": READS["whole_array"].replace("[{init}; 3]", "[{init}, {init}, {init}]"),
}

CRATE = """#![allow(unused)]
use std::mem::MaybeUninit;
use std::num::NonZero;
use std::ptr::NonNull;

#[repr(u8)]
#[derive(Clone, Copy)]
enum Level {{
    Low = 1,
    High = 2,
}}
#[derive(Clone, Copy)]
struct Wrap(char);
static GOOD: u32 = 7;
// Null or the address of GOOD, or either one plus one byte.
fn any_pointer() -> *const u32 {{
    let p = if esbmc::any_bool() {{ std::ptr::null() }} else {{ &raw const GOOD }};
    if esbmc::any_bool() {{ p.wrapping_byte_add(1) }} else {{ p }}
}}
// The address of GOOD or the one after its end.
fn any_aligned_pointer() -> *const u32 {{
    let p = &raw const GOOD;
    if esbmc::any_bool() {{ p.wrapping_add(1) }} else {{ p }}
}}
// The address of a `u32` on the heap, or 8, which is in no allocation.
fn any_box_pointer() -> *const u32 {{
    if esbmc::any_bool() {{ Box::into_raw(Box::new(7)) }} else {{ 8 as *const u32 }}
}}

fn take(v: {t}) {{
    std::mem::forget(v);
}}
fn make(x: {bits}) -> {t} {{
    let mut v: {t} = {init};
    unsafe {{ *(&raw mut v as *mut {bits}) = x }};
    v
}}

fn main() {{
    let x: {bits} = {source};
{assume}    {read}
}}
"""


def main():
    """Write every crate below the directory given on the command line."""
    for kind, (t, bits, init, valid) in TYPES.items():
        for route, body in READS.items():
            if "Box" in t:
                body = MOVED.get(route, body)
                # Dropping a dangling box is reported anyway.
                if body and "_w" in body:
                    body += "\n    std::mem::forget(_w);"
            if body is None:
                continue
            read = body.format(t=t, bits=bits, init=init)
            for suffix, assume in (("", f"    esbmc::assume({valid});\n"), ("_fail", "")):
                path = os.path.join(sys.argv[1], f"{route}_{kind}{suffix}")
                os.makedirs(path, exist_ok=True)
                with open(os.path.join(path, "main.rs"), "w", encoding="utf-8") as out:
                    out.write(
                        CRATE.format(t=t,
                                     bits=bits,
                                     init=init,
                                     assume=assume,
                                     read=read,
                                     source=SOURCES.get(kind, f"esbmc::any_{bits}()")))


if __name__ == "__main__":
    main()
