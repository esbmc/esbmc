#!/usr/bin/env python3
"""Write native-frontend harness crates for the behaviour "mutating immutable
bytes", which most verify-rust-std challenges exclude (esbmc#13180).

Each crate calls one function that writes through a raw pointer, targeted by
Challenges 2, 3 and 6, on the element `k` of a static array. OUT/<name>/main.rs
writes to a `static mut` and must read SUCCESSFUL; OUT/<name>_fail/main.rs
writes to an immutable static and must read FAILED. The index is
nondeterministic, the length of a copy is concrete.

usage: immutable_static_harnesses.py OUT
"""
import os
import sys

TYPES = ("u8", "u16", "u32", "u64", "u128", "i32", "usize")

WRITES = {
    "deref": "*p = v",
    "write": "p.write(v)",
    "write_unaligned": "p.write_unaligned(v)",
    "write_volatile": "p.write_volatile(v)",
    "write_bytes": "p.write_bytes(1, 1)",
    "replace": "p.replace(v)",
    "swap": "core::ptr::swap(p, &raw mut o)",
    "copy": "core::ptr::copy(&raw const o, p, 1)",
    "copy_nonoverlapping": "core::ptr::copy_nonoverlapping(&raw const o, p, 1)",
    "copy_from": "p.copy_from(&raw const o, 1)",
    "nonnull_write": "NonNull::new_unchecked(p).write(v)",
    "nonnull_copy_to": "NonNull::new_unchecked(&raw mut o).copy_to(NonNull::new_unchecked(p), 1)",
}

CRATE = """#![allow(unused)]
use core::ptr::NonNull;

static {mutability}X: [{t}; 4] = [1, 2, 3, 4];

fn main() {{
    let k = esbmc::any_usize();
    esbmc::assume(k < 4);
    let v = esbmc::any_{t}();
    let mut o = v;
    unsafe {{
        let p = (&raw {borrow} X as *mut {t}).add(k);
        {write};
        assert!(p.read() == {expected});
    }}
}}
"""


def main():
    """Write every crate below the directory given on the command line."""
    for name, write in WRITES.items():
        for t in TYPES:
            expected = "v"
            if name == "write_bytes":
                expected = f"{t}::from_ne_bytes([1; size_of::<{t}>()])"
            for suffix, mutability, borrow in (("", "mut ", "mut"), ("_fail", "", "const")):
                path = os.path.join(sys.argv[1], f"{name}_{t}{suffix}")
                os.makedirs(path, exist_ok=True)
                with open(os.path.join(path, "main.rs"), "w", encoding="utf-8") as crate:
                    crate.write(
                        CRATE.format(t=t,
                                     mutability=mutability,
                                     borrow=borrow,
                                     write=write,
                                     expected=expected))


if __name__ == "__main__":
    main()
