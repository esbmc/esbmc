#!/usr/bin/env python3
"""Write harness crates of the raw-pointer functions of Challenges 26 (`Rc`), 27
(`Arc`) and 29 (`Box`) for a `dyn`, for the native Rust frontend, one directory per
harness, each with a main.rs.

The value is a `u8`, a `u64` or a `()`, chosen nondeterministically, with any
bits. There is no loop and no bound. The harnesses call alloc's own functions;
no code is copied. A directory name that ends in `_fail` states a wrong value
and must read FAILED.

usage: dyn_raw_harnesses.py <output directory>
"""
import sys
from pathlib import Path

CRATE = """#![allow(unused_imports)]
#![feature(allocator_api, box_vec_non_null)]
use std::alloc::Global;
use PATH;
WEAK
trait Value {
    fn get(&self) -> u64;
}
impl Value for u8 {
    fn get(&self) -> u64 {
        (*self).into()
    }
}
impl Value for u64 {
    fn get(&self) -> u64 {
        *self
    }
}
impl Value for () {
    fn get(&self) -> u64 {
        0
    }
}

fn main() {
    let x = esbmc::any_u64();
    let r: OWNER<dyn Value> = match esbmc::any_u8() {
        0 => OWNER::new(x as u8),
        1 => OWNER::new(x),
        _ => OWNER::new(()),
    };
    let y = r.get();
    CALL
    assert!(CHECK);
}
"""
BOX = {
    "from_raw": "Box::from_raw(Box::into_raw(r))",
    "from_raw_in": "Box::from_raw_in(Box::into_raw_with_allocator(r).0, Global)",
    "from_non_null": "Box::from_non_null(Box::into_non_null(r))",
    "from_non_null_in": "Box::from_non_null_in(Box::into_non_null_with_allocator(r).0, Global)",
}
# The call, and the strong and the weak count after it.
COUNTED = {
    "from_raw": ("let r = unsafe { OWNER::from_raw(OWNER::into_raw(r)) };", 1, 0),
    "from_raw_in": (
        "let r = unsafe { OWNER::from_raw_in(OWNER::into_raw_with_allocator(r).0, Global) };", 1, 0),
    "increment": ("unsafe { OWNER::increment_strong_count(OWNER::as_ptr(&r)) };", 2, 0),
    "increment_in": (
        "unsafe { OWNER::increment_strong_count_in(OWNER::as_ptr(&r), Global) };", 2, 0),
    "decrement": ("unsafe { OWNER::decrement_strong_count(OWNER::into_raw(r.clone())) };", 1, 0),
    "decrement_in": (
        "unsafe { OWNER::decrement_strong_count_in(OWNER::into_raw(r.clone()), Global) };", 1, 0),
    "weak_from_raw": (
        "let w = unsafe { Weak::from_raw(OWNER::downgrade(&r).into_raw()) };\n"
        "    assert!(w.upgrade().is_some_and(|s| s.get() == y));", 1, 1),
    "weak_from_raw_in": (
        "let w = unsafe {\n"
        "        Weak::from_raw_in(OWNER::downgrade(&r).into_raw_with_allocator().0, Global)\n"
        "    };\n"
        "    assert!(w.upgrade().is_some_and(|s| s.get() == y));", 1, 1),
}
OWNERS = {"rc": ("Rc", "std::rc"), "arc": ("Arc", "std::sync"), "box": ("Box", "std::boxed")}


def crates():
    """Yield the name and source of each crate."""
    for prefix, (owner, module) in OWNERS.items():
        for name, call in (BOX if owner == "Box" else COUNTED).items():
            value = "r.get() == y && (y == x || y == x % 256 || y == 0)"
            if owner == "Box":
                call, weak = f"let r = unsafe {{ {call} }};", ""
            else:
                call, strong, weak_count = call
                weak = f"use {module}::Weak;\n"
                counts = f"(OWNER::strong_count(&r), OWNER::weak_count(&r)) == ({strong}, {weak_count})"
                value = f"{value} && {counts}"
            for suffix, check in (("", value), ("_fail", f"{value} && y != 200")):
                text = CRATE.replace("CALL", call).replace("CHECK", check).replace("WEAK", weak)
                text = text.replace("PATH", f"{module}::{owner}").replace("OWNER", owner)
                yield f"{prefix}_{name}_dyn{suffix}", text


def main():
    """Write the crates to the directory named on the command line."""
    root = Path(sys.argv[1])
    for name, text in crates():
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / name / "main.rs").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
