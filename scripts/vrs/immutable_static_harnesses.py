#!/usr/bin/env python3
"""Write native-frontend harness crates for the behaviour "mutating immutable
bytes", which most verify-rust-std challenges exclude (esbmc#13180,
esbmc#13276, esbmc#13373, esbmc#13374, esbmc#13630).

Each crate calls one function that writes through a raw pointer, targeted by
Challenges 2, 3 and 6, on the element `k` of an array held by a static, a `let`
binding (`let_*`), a parameter (`param_*`), a `move` closure that captures a
binding (`capture_*`), one in a `Box` (`box_*`), one that also changes another
captured variable (`mixed_*`) or a `let` binding whose destructor writes the array
(`drop_*`). OUT/<name>/main.rs writes to a
`mut` one and must read SUCCESSFUL; OUT/<name>_fail/main.rs writes to an
immutable one and must read FAILED. The index is nondeterministic, the length
of a copy is concrete.

usage: immutable_static_harnesses.py OUT
"""
import itertools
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

{before}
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
{after}"""

# What declares X, before and after the body of each crate.
HOLDERS = {
    "": ("static {mutability}X: [{t}; 4] = [1, 2, 3, 4];\n\nfn main() {{", ""),
    "let_": ("fn main() {{\n    let {mutability}X: [{t}; 4] = [1, 2, 3, 4];", ""),
    "param_": ("fn run({mutability}X: [{t}; 4]) {{", "\nfn main() {\n    run([1, 2, 3, 4]);\n}\n"),
    "capture_": ("fn main() {{\n    let {mutability}X: [{t}; 4] = [1, 2, 3, 4];\n"
                 "    let mut run = move || {{", ";\n    run();\n}\n"),
    "box_": ("fn main() {{\n    let {mutability}X: [{t}; 4] = [1, 2, 3, 4];\n"
             "    let mut run: Box<dyn FnMut()> = Box::new(move || {{", ");\n    run();\n}\n"),
    "mixed_": ("fn main() {{\n    let {mutability}X: [{t}; 4] = [1, 2, 3, 4];\n"
               "    let mut calls = 0u32;\n    let mut run = move || {{\n    calls += 1;",
               ";\n    run();\n}\n"),
    "drop_": ("#[repr(transparent)]\nstruct Guard([{t}; 4]);\n\nimpl Drop for Guard {{\n"
              "    fn drop(&mut self) {{\n        self.0 = [0; 4];\n    }}\n}}\n\n"
              "fn main() {{\n    let {mutability}X = Guard([1, 2, 3, 4]);", ""),
}


def write_crate(name, source):
    """Write one crate below the directory given on the command line."""
    path = os.path.join(sys.argv[1], name)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "main.rs"), "w", encoding="utf-8") as crate:
        crate.write(source)


def main():
    """Write every crate."""
    for holder, name, t in itertools.product(HOLDERS, WRITES, TYPES):
        before, after = HOLDERS[holder]
        expected = "v"
        if name == "write_bytes":
            expected = f"{t}::from_ne_bytes([1; size_of::<{t}>()])"
        for suffix, mutability, borrow in (("", "mut ", "mut"), ("_fail", "", "const")):
            write_crate(
                f"{holder}{name}_{t}{suffix}",
                CRATE.format(before=before.format(mutability=mutability, t=t),
                             after=after,
                             t=t,
                             borrow=borrow,
                             write=WRITES[name],
                             expected=expected))


if __name__ == "__main__":
    main()
