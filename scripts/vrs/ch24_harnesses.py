#!/usr/bin/env python3
"""Write the Challenge 24 (`Vec` functions part 2) harness crates for the
native Rust frontend, one directory per harness, each with a main.rs.

A harness builds a `Vec<T>` of 3 nondeterministic elements (`T` is `u8` and
`u32`), turns it into a `vec::IntoIter` or passes it to the function under
test, and states the result in safe Rust. The functions the challenge lists
are reached through the public API that calls them (`nth` for `advance_by`,
`extend` for `spec_extend`, `collect` for `from_iter`, `vec![x; n]` for
`from_elem`, `zip` for `__iterator_get_unchecked`), which runs alloc's own MIR.
Nothing is copied. The challenge requires unbounded verification for a generic
`T`; every crate here is bounded and monomorphic, so no result solves it. The
harnesses are not Kani's: "expected" is the verdict the documentation gives. A
directory name ending in `_fail` states a wrong property and must read FAILED.

usage: ch24_harnesses.py <output directory>
"""
import sys
from pathlib import Path

CRATES = {}


def add(name, body, prelude="", items=""):
    CRATES[name] = prelude + items + "fn main() {\n" + body + "}\n"


for T in ("u8", "u32"):
    ELEMENTS = f"    let a: [{T}; 3] = [" + ", ".join([f"esbmc::any_{T}()"] * 3) + "];\n"
    VEC = ELEMENTS + "    let v = vec![a[0], a[1], a[2]];\n"
    ITER = VEC + "    let mut it = v.into_iter();\n"

    def pair(name, setup, good, bad, prelude="", items=""):
        # pylint: disable=cell-var-from-loop
        add(f"{name}_{T}", setup + good, prelude, items)
        add(f"{name}_{T}_fail", setup + bad, prelude, items)

    pair("as_slice", ITER + "    it.next();\n    let s = it.as_slice();\n",
         "    assert!(s.len() == 2 && s[0] == a[1] && s[1] == a[2]);\n",
         "    assert!(s[0] == a[0]);\n")
    pair("as_mut_slice", ITER + "    it.as_mut_slice()[1] = 7;\n    it.next();\n",
         "    assert!(it.next() == Some(7));\n    assert!(it.next() == Some(a[2]));\n",
         "    assert!(it.next() == Some(a[1]));\n")
    # forget_allocation_drop_remaining and the in-place from_iter
    pair("collect_in_place",
         ITER + "    it.next();\n    let w: Vec<" + T + "> = it.map(|x| x ^ 1).collect();\n",
         "    assert!(w.len() == 2 && w[0] == a[1] ^ 1 && w[1] == a[2] ^ 1);\n",
         "    assert!(w[0] == a[1]);\n")
    pair("into_vecdeque",
         VEC + f"    let d: VecDeque<{T}> = v.into_iter().collect();\n",
         "    assert!(d.len() == 3 && d[0] == a[0] && d[2] == a[2]);\n",
         "    assert!(d.len() == 2);\n",
         prelude="use std::collections::VecDeque;\n\n")
    pair("next", ITER + "    assert!(it.next() == Some(a[0]));\n    it.next();\n    it.next();\n",
         "    assert!(it.next().is_none());\n", "    assert!(it.next().is_some());\n")
    pair("size_hint", ITER + "    it.next();\n", "    assert!(it.size_hint() == (2, Some(2)));\n",
         "    assert!(it.size_hint().0 == 3);\n")
    pair(
        "nth", ITER + "    let x = it.nth(1);\n",
        "    assert!(x == Some(a[1]) && it.next() == Some(a[2]));\n"
        "    assert!(it.nth(3).is_none() && it.len() == 0);\n", "    assert!(x == Some(a[0]));\n")
    pair("fold", ITER + "    let x = it.fold(0, |s, x| s ^ x);\n",
         "    assert!(x == a[0] ^ a[1] ^ a[2]);\n", "    assert!(x == a[0] ^ a[1]);\n")
    pair(
        "try_fold", ITER + f"    let x = it.try_fold(0{T}, |s, x| s.checked_add(x));\n",
        "    let e = a[0].checked_add(a[1]).and_then(|s| s.checked_add(a[2]));\n"
        "    assert!(x == e);\n", "    assert!(x.is_some());\n")
    pair(
        "zip_get_unchecked", ITER + "    let b = [1, 2, 3];\n"
        "    let mut z = it.by_ref().zip(b.iter());\n    let x = z.next();\n",
        "    assert!(x == Some((a[0], &1)));\n", "    assert!(x == Some((a[1], &1)));\n")
    pair(
        "zip_owned", VEC + f"    let w: Vec<{T}> = vec![1, 2, 3];\n"
        "    let mut z = v.into_iter().zip(w);\n    z.next();\n    let x = z.next();\n",
        "    assert!(x == Some((a[1], 2)));\n", "    assert!(x == Some((a[1], 3)));\n")
    pair(
        "next_back", ITER + "    let x = it.next_back();\n",
        "    assert!(x == Some(a[2]) && it.next() == Some(a[0]));\n"
        "    assert!(it.next_back() == Some(a[1]) && it.next_back().is_none());\n",
        "    assert!(x == Some(a[0]));\n")
    pair(
        "nth_back", ITER + "    let x = it.nth_back(1);\n",
        "    assert!(x == Some(a[1]) && it.next_back() == Some(a[0]));\n"
        "    assert!(it.nth_back(2).is_none());\n", "    assert!(x == Some(a[2]));\n")
    pair("drop", ITER + "    let x = it.next();\n    drop(it);\n",
         "    assert!(x == Some(a[0]));\n", "    assert!(x == Some(a[1]));\n")
    pair(
        "extract_if", ELEMENTS + "    let mut v = vec![a[0], a[1], a[2]];\n"
        "    let mut e = v.extract_if(.., |x| *x > 100);\n    let x = e.next();\n    drop(e);\n",
        "    if a[0] > 100 {\n"
        "        assert!(x == Some(a[0]) && v.len() == 2 && v[0] == a[1]);\n    }\n",
        "    assert!(v.len() == 3);\n")
    pair("extend_into_iter", ELEMENTS + "    let mut v = vec![a[0]];\n"
         "    v.extend(vec![a[1], a[2]]);\n",
         "    assert!(v.len() == 3 && v[0] == a[0] && v[1] == a[1] && v[2] == a[2]);\n",
         "    assert!(v[1] == a[2]);\n")
    pair("extend_slice_iter", ELEMENTS + "    let mut v = vec![a[0]];\n"
         "    v.extend(a[1..].iter());\n",
         "    assert!(v.len() == 3 && v[0] == a[0] && v[1] == a[1] && v[2] == a[2]);\n",
         "    assert!(v[1] == a[2]);\n")
    pair(
        "extend_map", ELEMENTS + "    let mut v = vec![a[0]];\n"
        "    v.extend((0..2usize).map(|i| a[i + 1]));\n",
        "    assert!(v.len() == 3 && v[0] == a[0] && v[1] == a[1] && v[2] == a[2]);\n",
        "    assert!(v[1] == a[2]);\n")
    pair("from_iter_into_iter", ITER + f"    let w: Vec<{T}> = it.collect();\n",
         "    assert!(w.len() == 3 && w[0] == a[0] && w[2] == a[2]);\n",
         "    assert!(w.len() == 2);\n")
    pair("from_iter_advanced", ITER + "    it.next();\n    it.next();\n"
         f"    let w: Vec<{T}> = it.collect();\n", "    assert!(w.len() == 1 && w[0] == a[2]);\n",
         "    assert!(w[0] == a[0]);\n")
    pair("from_iter_range_map",
         ELEMENTS + f"    let w: Vec<{T}> = (0..3usize).map(|i| a[i]).collect();\n",
         "    assert!(w.len() == 3 && w[0] == a[0] && w[2] == a[2]);\n",
         "    assert!(w[2] == a[1]);\n")
    pair(
        "from_iter_nested", ELEMENTS + "    let mut i = 0;\n"
        f"    let w: Vec<{T}> = std::iter::from_fn(|| {{\n        i += 1;\n"
        "        if i <= 3 { Some(a[i - 1]) } else { None }\n    }).collect();\n",
        "    assert!(w.len() == 3 && w[0] == a[0] && w[2] == a[2]);\n",
        "    assert!(w[2] == a[1]);\n")

for T in ("u8", "i8"):
    SETUP = f"    let x = esbmc::any_{T}();\n    let v = vec![x; 3];\n"
    add(f"from_elem_{T}", SETUP + "    assert!(v.len() == 3 && v[0] == x && v[2] == x);\n")
    add(f"from_elem_{T}_fail", SETUP + "    assert!(v[1] == 0);\n")
add("from_elem_unit", "    let v = vec![(); 3];\n    assert!(v.len() == 3);\n")
add("from_elem_unit_fail", "    let v = vec![(); 3];\n    assert!(v.len() == 0);\n")


def main():
    out = Path(sys.argv[1])
    for name, source in CRATES.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "main.rs").write_text(source)


main()
