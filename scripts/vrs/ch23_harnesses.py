#!/usr/bin/env python3
"""Write the Challenge 23 (`Vec` functions part 1) harness crates for the
native Rust frontend, one directory per harness, each with a main.rs.

A harness builds a `Vec<T>` of 3 nondeterministic elements (`T` is `u8` and
`u32`), calls the function under test and states the result in safe Rust. The
private functions the challenge lists are reached through the public API that
calls them (`append` for `append_elements`, `extend_from_within` for
`spec_extend_from_within` and `split_at_spare_mut_with_len`, `resize` for
`extend_with`, `extend` for `extend_desugared` and `extend_trusted`), which
runs alloc's own MIR. Nothing is copied. The challenge requires unbounded
verification for a generic `T`; every crate here is bounded and monomorphic,
so no result solves it. The harnesses are not Kani's: "expected" is the verdict
the documentation gives. A directory name ending in `_fail` states a wrong
property and must read FAILED.

Not generated, as they need an unstable feature: `from_nonnull` and
`from_nonnull_in` (named `from_parts` and `from_parts_in` in the pinned
toolchain), `into_raw_parts_with_alloc`, `push_within_capacity` and the public
`split_at_spare_mut`.

usage: ch23_harnesses.py <output directory>
"""
import sys
from pathlib import Path

CRATES = {}


def add(name, body):
    CRATES[name] = "fn main() {\n" + body + "}\n"


for T in ("u8", "u32"):
    ELEMENTS = f"    let a: [{T}; 3] = [" + ", ".join([f"esbmc::any_{T}()"] * 3) + "];\n"
    VEC = ELEMENTS + "    let mut v = vec![a[0], a[1], a[2]];\n"
    FIXED = ELEMENTS + "    let v = vec![a[0], a[1], a[2]];\n"

    def pair(name, setup, good, bad):
        # pylint: disable=cell-var-from-loop
        add(f"{name}_{T}", setup + good)
        add(f"{name}_{T}_fail", setup + bad)

    pair(
        "from_raw_parts", VEC + "    let (p, l, c) = (v.as_mut_ptr(), v.len(), v.capacity());\n"
        "    std::mem::forget(v);\n    let w = unsafe { Vec::from_raw_parts(p, l, c) };\n",
        "    assert!(w.len() == 3 && w[0] == a[0] && w[2] == a[2]);\n",
        "    assert!(w[0] == a[2]);\n")
    pair("into_boxed_slice", FIXED + "    let b = v.into_boxed_slice();\n",
         "    assert!(b.len() == 3 && b[0] == a[0] && b[2] == a[2]);\n",
         "    assert!(b[0] == a[2]);\n")
    pair(
        "truncate", VEC + "    let n = esbmc::any_usize();\n    v.truncate(n);\n",
        "    assert!(v.len() == if n < 3 { n } else { 3 });\n"
        "    assert!(n == 0 || v[0] == a[0]);\n", "    assert!(v.len() == n);\n")
    pair(
        "set_len", VEC + "    let n = esbmc::any_usize();\n    esbmc::assume(n <= 3);\n"
        "    unsafe { v.set_len(n) };\n", "    assert!(v.len() == n && (n < 2 || v[1] == a[1]));\n",
        "    assert!(v.len() == 3);\n")
    pair(
        "swap_remove", VEC + "    let i = esbmc::any_usize();\n    esbmc::assume(i < 3);\n"
        "    let x = v.swap_remove(i);\n",
        "    assert!(x == a[i] && v.len() == 2 && (i == 2 || v[i] == a[2]));\n",
        "    assert!(x == a[2]);\n")
    pair("insert", VEC + f"    let x = esbmc::any_{T}();\n    v.insert(1, x);\n",
         "    assert!(v.len() == 4 && v[0] == a[0] && v[1] == x && v[2] == a[1]);\n",
         "    assert!(v[2] == x);\n")
    pair(
        "remove", VEC + "    let i = esbmc::any_usize();\n    esbmc::assume(i < 3);\n"
        "    let x = v.remove(i);\n",
        "    assert!(x == a[i] && v.len() == 2 && (i == 2 || v[1] == a[2]));\n",
        "    assert!(x == a[0]);\n")
    pair(
        "retain_mut", VEC + "    v.retain_mut(|x| {\n        *x ^= 1;\n        *x != 0\n    });\n",
        "    assert!(v.len() <= 3);\n    if a[0] != 1 {\n        assert!(v[0] == a[0] ^ 1);\n    }\n",
        "    assert!(v.len() == 3);\n")
    pair(
        "dedup_by", VEC + "    v.dedup_by(|x, y| *x == *y);\n",
        "    assert!(v[0] == a[0] && v.len() >= 1);\n"
        "    assert!(a[0] != a[1] || v.len() <= 2);\n", "    assert!(v.len() == 3);\n")
    pair("push", VEC + f"    let x = esbmc::any_{T}();\n    v.push(x);\n",
         "    assert!(v.len() == 4 && v[3] == x && v[0] == a[0]);\n",
         "    assert!(v[3] == a[2]);\n")
    pair("pop", VEC + "    let x = v.pop();\n",
         "    assert!(x == Some(a[2]) && v.len() == 2 && v[1] == a[1]);\n",
         "    assert!(x == Some(a[1]));\n")
    pair(
        "append", ELEMENTS + "    let mut v = vec![a[0]];\n    let mut w = vec![a[1], a[2]];\n"
        "    v.append(&mut w);\n",
        "    assert!(v.len() == 3 && w.is_empty() && v[0] == a[0] && v[2] == a[2]);\n",
        "    assert!(v[1] == a[2]);\n")
    pair("drain", VEC + "    let x = v.drain(..2).next();\n",
         "    assert!(x == Some(a[0]) && v.len() == 1 && v[0] == a[2]);\n",
         "    assert!(v[0] == a[1]);\n")
    pair("clear", VEC + "    v.clear();\n", "    assert!(v.is_empty() && v.capacity() >= 3);\n",
         "    assert!(v.len() == 3);\n")
    pair(
        "split_off", VEC + "    let w = v.split_off(1);\n",
        "    assert!(v.len() == 1 && v[0] == a[0]);\n"
        "    assert!(w.len() == 2 && w[0] == a[1] && w[1] == a[2]);\n",
        "    assert!(w[0] == a[2]);\n")
    pair("leak", FIXED + "    let s = v.leak();\n    s[1] = 7;\n",
         "    assert!(s.len() == 3 && s[0] == a[0] && s[1] == 7);\n",
         "    assert!(s[1] == a[1]);\n")
    pair(
        "spare_capacity_mut", ELEMENTS + f"    let mut v: Vec<{T}> = Vec::with_capacity(3);\n"
        "    v.push(a[0]);\n    let s = v.spare_capacity_mut();\n    let n = s.len();\n"
        "    s[0].write(a[1]);\n    unsafe { v.set_len(2) };\n",
        "    assert!(n >= 2 && v[0] == a[0] && v[1] == a[1]);\n", "    assert!(v[1] == a[0]);\n")
    pair("extend_from_within", VEC + "    v.extend_from_within(1..);\n",
         "    assert!(v.len() == 5 && v[2] == a[2] && v[3] == a[1] && v[4] == a[2]);\n",
         "    assert!(v[3] == a[2]);\n")
    pair(
        "into_flattened", ELEMENTS + "    let v = vec![[a[0], a[1]], [a[2], a[0]]];\n"
        "    let w = v.into_flattened();\n",
        "    assert!(w.len() == 4 && w[1] == a[1] && w[2] == a[2]);\n",
        "    assert!(w[2] == a[1]);\n")
    pair("extend_with", VEC + f"    let x = esbmc::any_{T}();\n    v.resize(5, x);\n",
         "    assert!(v.len() == 5 && v[2] == a[2] && v[3] == x && v[4] == x);\n",
         "    assert!(v[4] == a[2]);\n")
    pair("deref", FIXED + f"    let s: &[{T}] = &v;\n",
         "    assert!(s.len() == 3 && s[0] == a[0] && s[2] == a[2]);\n",
         "    assert!(s[0] == a[2]);\n")
    pair("deref_mut", VEC + f"    let s: &mut [{T}] = &mut v;\n    s[1] = 7;\n",
         "    assert!(v[0] == a[0] && v[1] == 7);\n", "    assert!(v[1] == a[1]);\n")
    pair("into_iter", FIXED + "    let mut it = v.into_iter();\n    it.next();\n",
         "    assert!(it.len() == 2 && it.next() == Some(a[1]));\n",
         "    assert!(it.next() == Some(a[2]));\n")
    pair(
        "extend_desugared", ELEMENTS + "    let mut v = vec![a[0]];\n    let mut i = 0;\n"
        "    v.extend(std::iter::from_fn(|| {\n        i += 1;\n"
        "        if i <= 2 { Some(a[i]) } else { None }\n    }));\n",
        "    assert!(v.len() == 3 && v[0] == a[0] && v[2] == a[2]);\n",
        "    assert!(v[1] == a[2]);\n")
    pair("extend_trusted", ELEMENTS + "    let mut v = vec![a[0]];\n"
         "    v.extend((1..3usize).map(|i| a[i]));\n",
         "    assert!(v.len() == 3 && v[0] == a[0] && v[2] == a[2]);\n",
         "    assert!(v[1] == a[2]);\n")
    pair("extract_if", VEC + "    let x = v.extract_if(.., |x| *x > 100).next();\n",
         "    assert!(a[0] <= 100 || (x == Some(a[0]) && v.len() == 2 && v[0] == a[1]));\n",
         "    assert!(v.len() == 3);\n")
    pair("drop", FIXED + "    let x = v[1];\n    drop(v);\n", "    assert!(x == a[1]);\n",
         "    assert!(x == a[0]);\n")
    pair("try_from",
         FIXED + f"    let r: Result<[{T}; 3], Vec<{T}>> = std::convert::TryFrom::try_from(v);\n",
         "    assert!(r.is_ok_and(|b| b[0] == a[0] && b[2] == a[2]));\n",
         "    assert!(r.is_err());\n")


def main():
    out = Path(sys.argv[1])
    for name, source in CRATES.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "main.rs").write_text(source)


main()
