#!/usr/bin/env python3
"""Write the Challenge 25 (`VecDeque`) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

A harness builds a `VecDeque<u8>` of N nondeterministic elements (N is 3) with
`push_back` or `push_front`, applies one public method of the challenge's
second table and states the result in safe Rust, reading the queue back by
indexing. The challenge's unsafe helpers (`push_unchecked`, `buffer_read`,
`buffer_write`, `copy`, `wrap_copy`, `copy_slice`, `write_iter`, ...) are
private in `alloc`; the harnesses reach them through the public methods, which
run alloc's own MIR. Nothing is copied. The challenge requires unbounded
verification for a generic `T`; every crate here is bounded (N elements) and
monomorphic, so no result solves the challenge. They are not Kani's contracts:
"expected" is the verdict the specification gives. A directory name ending in
`_fail` states a wrong property and must read FAILED.

usage: ch25_harnesses.py <output directory>
"""
import sys
from pathlib import Path

N = 3

PRE = "use std::collections::VecDeque;\n\n"


def build(push_front=False):
    s = "    let a: [u8; N] = [" + ", ".join(["esbmc::any_u8()"] * N) + "];\n"
    s += "    let mut d: VecDeque<u8> = VecDeque::new();\n"
    s += "    let mut i = 0;\n    while i < N {\n"
    s += "        d.push_front(a[i]);\n" if push_front else "        d.push_back(a[i]);\n"
    s += "        i += 1;\n    }\n"
    return s


CRATES = {}


def add(name, body, push_front=False):
    CRATES[name] = PRE + f"const N: usize = {N};\n\nfn main() {{\n" + build(
        push_front) + body + "}\n"


for tag, front in (("", False), ("_pf", True)):
    r = ("a[N - 1 - {}]" if front else "a[{}]").format
    add(
        "get" + tag, f"""    assert!(d.get(0) == Some(&{r(0)}));
    assert!(d.get(N - 1) == Some(&{r(N - 1)}));
    assert!(d.get(N).is_none());
""", front)
    add("get_fail" + tag, """    assert!(d.get(N).is_some());
""", front)
    add(
        "get_mut" + tag, f"""    let v = esbmc::any_u8();
    if let Some(x) = d.get_mut(1) {{
        *x = v;
    }} else {{
        assert!(false);
    }}
    assert!(d[1] == v && d[0] == {r(0)} && d[2] == {r(2)});
    assert!(d.get_mut(N).is_none());
""", front)
    add(
        "get_mut_fail" + tag, """    let v = esbmc::any_u8();
    if let Some(x) = d.get_mut(1) {
        *x = v;
    }
    assert!(d[1] == a[1]);
""", front)
    add("swap" + tag, f"""    d.swap(0, 2);
    assert!(d[0] == {r(2)} && d[2] == {r(0)} && d[1] == {r(1)});
""", front)
    add("swap_oob_fail" + tag, """    d.swap(0, N);
""", front)
    add(
        "truncate" + tag, f"""    d.truncate(1);
    assert!(d.len() == 1 && d[0] == {r(0)});
    d.truncate(5);
    assert!(d.len() == 1);
""", front)
    add("truncate_fail" + tag, """    d.truncate(1);
    assert!(d.len() == 2);
""", front)
    add(
        "make_contiguous" + tag, f"""    let s = d.make_contiguous();
    assert!(s.len() == N && s[0] == {r(0)} && s[1] == {r(1)} && s[2] == {r(2)});
""", front)
    add("make_contiguous_fail" + tag, """    let s = d.make_contiguous();
    assert!(s[0] == a[1]);
""", front)
    add("as_slices" + tag, """    let (x, y) = d.as_slices();
    assert!(x.len() + y.len() == N);
""", front)
    add("as_mut_slices" + tag, """    let (x, y) = d.as_mut_slices();
    assert!(x.len() + y.len() == N);
""", front)
    add(
        "rotate_left" + tag, f"""    d.rotate_left(1);
    assert!(d[0] == {r(1)} && d[1] == {r(2)} && d[2] == {r(0)});
""", front)
    add("rotate_left_fail" + tag, f"""    d.rotate_left(1);
    assert!(d[0] == {r(0)});
""", front)
    add(
        "rotate_right" + tag, f"""    d.rotate_right(1);
    assert!(d[0] == {r(2)} && d[1] == {r(0)} && d[2] == {r(1)});
""", front)
    add("rotate_oob_fail" + tag, """    d.rotate_left(N + 1);
""", front)
    add(
        "insert" + tag, f"""    let v = esbmc::any_u8();
    d.insert(1, v);
    assert!(d.len() == N + 1);
    assert!(d[0] == {r(0)} && d[1] == v && d[2] == {r(1)} && d[3] == {r(2)});
""", front)
    add("insert_oob_fail" + tag, """    d.insert(N + 1, 0);
""", front)
    add(
        "remove" + tag, f"""    let x = d.remove(1);
    assert!(x == Some({r(1)}));
    assert!(d.len() == N - 1 && d[0] == {r(0)} && d[1] == {r(2)});
    assert!(d.remove(N).is_none());
""", front)
    add("remove_fail" + tag, """    let x = d.remove(1);
    assert!(x == Some(a[0]));
""", front)
    add(
        "split_off" + tag, f"""    let t = d.split_off(1);
    assert!(d.len() == 1 && t.len() == N - 1);
    assert!(d[0] == {r(0)} && t[0] == {r(1)} && t[1] == {r(2)});
""", front)
    add("split_off_oob_fail" + tag, """    let t = d.split_off(N + 1);
""", front)
    add(
        "append" + tag, f"""    let mut e: VecDeque<u8> = VecDeque::new();
    e.push_back(7);
    d.append(&mut e);
    assert!(e.is_empty() && d.len() == N + 1 && d[N] == 7 && d[0] == {r(0)});
""", front)
    add(
        "retain_mut" + tag, f"""    d.retain_mut(|x| *x > 100);
    let mut k = 0;
    let mut i = 0;
    while i < N {{
        let e = {r("i")};
        if e > 100 {{
            assert!(k < d.len() && d[k] == e);
            k += 1;
        }}
        i += 1;
    }}
    assert!(d.len() == k);
""", front)
    add("retain_mut_fail" + tag, """    d.retain_mut(|x| *x > 100);
    assert!(d.len() == N);
""", front)
    add(
        "resize_with" + tag, f"""    d.resize_with(N + 2, || 9);
    assert!(d.len() == N + 2 && d[N] == 9 && d[N + 1] == 9 && d[0] == {r(0)});
    d.resize_with(1, || 9);
    assert!(d.len() == 1);
""", front)
    add(
        "reserve" + tag, f"""    d.reserve(10);
    assert!(d.capacity() >= N + 10);
    assert!(d.len() == N && d[0] == {r(0)} && d[N - 1] == {r(N - 1)});
""", front)
    add(
        "reserve_exact" + tag, f"""    d.reserve_exact(10);
    assert!(d.capacity() >= N + 10);
    assert!(d[0] == {r(0)} && d[N - 1] == {r(N - 1)});
""", front)
    add("try_reserve" + tag, f"""    assert!(d.try_reserve(10).is_ok());
    assert!(d[0] == {r(0)});
""", front)
    add(
        "shrink_to" + tag, f"""    d.shrink_to(0);
    assert!(d.len() == N && d[0] == {r(0)} && d[N - 1] == {r(N - 1)});
""", front)
    add(
        "drain" + tag, f"""    let mut it = d.drain(1..);
    assert!(it.next() == Some({r(1)}));
    assert!(it.next() == Some({r(2)}));
    assert!(it.next().is_none());
    drop(it);
    assert!(d.len() == 1 && d[0] == {r(0)});
""", front)
    add("range" + tag, f"""    let mut it = d.range(1..);
    assert!(it.next() == Some(&{r(1)}));
""", front)
    add(
        "pop" + tag, f"""    assert!(d.pop_front() == Some({r(0)}));
    assert!(d.pop_back() == Some({r(2)}));
    assert!(d.len() == 1 && d[0] == {r(1)});
""", front)
    add(
        "push_grow" + tag, """    let mut e: VecDeque<u8> = VecDeque::with_capacity(1);
    let mut i = 0;
    while i < N {
        e.push_front(a[i]);
        e.push_back(a[i]);
        i += 1;
    }
    assert!(e.len() == 2 * N);
    assert!(e[0] == a[N - 1] && e[N] == a[0]);
""", front)
    add("iter" + tag, f"""    let mut it = d.iter();
    assert!(it.next() == Some(&{r(0)}));
""", front)


def main():
    out = Path(sys.argv[1])
    for name, src in CRATES.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        (out / name / "main.rs").write_text(src)


main()
