#!/usr/bin/env python3
"""Write the Challenge 31 (`BinaryHeap`) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

A harness builds a `BinaryHeap<u8>` of N nondeterministic elements (N in 2 and
3) with the public API and states the specification in safe Rust. The
challenge's target functions (`Hole::*`, `sift_up`, `sift_down_range`,
`sift_down`, `sift_down_to_bottom`, `rebuild`, `rebuild_tail`) are private and
generic in `alloc`; the harnesses reach them through `push`, `pop`,
`peek_mut`, `From<Vec<T>>`, `append`, `extend`, `into_sorted_vec` and `retain`,
which call alloc's own MIR. Nothing is copied from alloc. The challenge
requires unbounded verification for a generic `T` and any `Ord` (including an
inconsistent one); every crate here is bounded (N elements) and monomorphic,
so no result solves the challenge. `bad_ord_*` crates use a user type whose
`Ord` is nondeterministic. These are not Kani's contracts: "expected" is the
verdict the specification gives. A directory name ending in `_fail` states a
wrong property and must read FAILED.

usage: ch31_harnesses.py <output directory>
"""
import sys
from pathlib import Path

SIZES = [2, 3]

BAD = """#[derive(Clone, Copy, PartialEq, Eq)]
struct Bad(u8);
impl PartialOrd for Bad {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for Bad {
    fn cmp(&self, _other: &Self) -> core::cmp::Ordering {
        match esbmc::any_u8() % 3 {
            0 => core::cmp::Ordering::Less,
            1 => core::cmp::Ordering::Equal,
            _ => core::cmp::Ordering::Greater,
        }
    }
}

"""


def vals(n, name="a"):
    return (f"    let mut {name}: [u8; {n}] = [" + ", ".join(["esbmc::any_u8()"] * n) + "];\n")


MAXLOOP = """    let mut m = a[0];
    let mut i = 1;
    while i < N {
        if a[i] > m {
            m = a[i];
        }
        i += 1;
    }
"""


def heap(n):
    return (vals(n) + "    let mut h = BinaryHeap::new();\n    let mut i = 0;\n"
            "    while i < N {\n        h.push(a[i]);\n        i += 1;\n    }\n")


def crates(n):
    out = {}
    pre = "use std::collections::BinaryHeap;\n\n"

    def add(name, body, extra="", features=""):
        out[f"{name}_{n}"] = (f"{features}{pre}{extra}const N: usize = {n};\n\n"
                              f"fn main() {{\n{body}}}\n")

    add("push_peek", heap(n) + MAXLOOP + """    assert!(h.len() == N);
    assert!(h.peek() == Some(&m));
""")
    add("push_peek_fail", heap(n) + MAXLOOP + """    assert!(h.peek() == Some(&a[0]));
""")
    add("pop_order", heap(n) + """    let mut prev = 255u8;
    let mut sum = 0u32;
    let mut k = 0;
    while k < N {
        let x = h.pop().unwrap();
        assert!(x <= prev);
        prev = x;
        sum += x as u32;
        k += 1;
    }
    assert!(h.pop().is_none());
    assert!(h.is_empty());
    let mut s = 0u32;
    let mut j = 0;
    while j < N {
        s += a[j] as u32;
        j += 1;
    }
    assert!(sum == s);
""")
    add("pop_order_fail", heap(n) + """    let x = h.pop().unwrap();
    let y = h.pop().unwrap();
    assert!(x <= y);
""")
    add("into_sorted_vec", heap(n) + """    let v = h.into_sorted_vec();
    assert!(v.len() == N);
    let mut i = 1;
    while i < N {
        assert!(v[i - 1] <= v[i]);
        i += 1;
    }
""")
    add("into_sorted_vec_fail", heap(n) + """    let v = h.into_sorted_vec();
    assert!(v[0] >= v[1]);
""")
    add("from_vec", vals(n) + """    let mut v = Vec::new();
    let mut i = 0;
    while i < N {
        v.push(a[i]);
        i += 1;
    }
    let h = BinaryHeap::from(v);
""" + MAXLOOP + """    assert!(h.len() == N);
    assert!(h.peek() == Some(&m));
""")
    add("append", heap(n) + """    let mut g = BinaryHeap::new();
    g.push(esbmc::any_u8());
    g.push(esbmc::any_u8());
    let mg = *g.peek().unwrap();
    let mh = *h.peek().unwrap();
    h.append(&mut g);
    assert!(g.is_empty());
    assert!(h.len() == N + 2);
    assert!(*h.peek().unwrap() == if mg > mh { mg } else { mh });
""")
    add("extend", heap(n) + MAXLOOP + """    let e = esbmc::any_u8();
    h.extend([e, e]);
    assert!(h.len() == N + 2);
    assert!(*h.peek().unwrap() == if e > m { e } else { m });
""")
    add("peek_mut_deref_mut", heap(n) + """    let e = esbmc::any_u8();
    let mut rest_max = 0u8;
    {
        let top = *h.peek().unwrap();
        let mut pm = h.peek_mut().unwrap();
        assert!(*pm == top);
        *pm = e;
    }
    assert!(h.len() == N);
    let mut prev = 255u8;
    let mut k = 0;
    while k < N {
        let x = h.pop().unwrap();
        assert!(x <= prev);
        prev = x;
        k += 1;
    }
    let _ = &mut rest_max;
""")
    add("peek_mut_deref_mut_fail", heap(n) + """    let e = esbmc::any_u8();
    {
        let mut pm = h.peek_mut().unwrap();
        *pm = e;
    }
    assert!(*h.peek().unwrap() == e);
""")
    add("peek_mut_pop", heap(n) + MAXLOOP + """    let pm = h.peek_mut().unwrap();
    let x = std::collections::binary_heap::PeekMut::pop(pm);
    assert!(x == m);
    assert!(h.len() == N - 1);
""")
    add("peek_mut_forget", heap(n) + """    {
        let mut pm = h.peek_mut().unwrap();
        *pm = esbmc::any_u8();
        std::mem::forget(pm);
    }
    assert!(h.len() == 1);
    let _ = h.pop();
    h.push(esbmc::any_u8());
    assert!(h.len() >= 1);
""")
    add("retain", heap(n) + """    let t = esbmc::any_u8();
    h.retain(|x| *x >= t);
    let mut prev = 255u8;
    while let Some(x) = h.pop() {
        assert!(x >= t);
        assert!(x <= prev);
        prev = x;
    }
""")
    add("clear_into_vec", heap(n) + """    let v = h.clone().into_vec();
    assert!(v.len() == N);
    h.clear();
    assert!(h.is_empty());
    assert!(h.peek().is_none());
""")
    add("bad_ord_push_pop", """    let mut h = BinaryHeap::new();
    let mut i = 0;
    while i < N {
        h.push(Bad(esbmc::any_u8()));
        i += 1;
    }
    assert!(h.len() == N);
    let mut k = 0;
    while let Some(_) = h.pop() {
        k += 1;
    }
    assert!(k == N);
""", extra=BAD)
    add("bad_ord_peek_mut", """    let mut h = BinaryHeap::new();
    let mut i = 0;
    while i < N {
        h.push(Bad(esbmc::any_u8()));
        i += 1;
    }
    {
        let mut pm = h.peek_mut().unwrap();
        *pm = Bad(esbmc::any_u8());
    }
    assert!(h.len() == N);
    let v = h.into_sorted_vec();
    assert!(v.len() == N);
""", extra=BAD)
    add("bad_ord_from_vec", """    let mut v = Vec::new();
    let mut i = 0;
    while i < N {
        v.push(Bad(esbmc::any_u8()));
        i += 1;
    }
    let h = BinaryHeap::from(v);
    assert!(h.len() == N);
""", extra=BAD)
    add("drain_sorted", heap(n) + """    let v: Vec<u8> = h.drain_sorted().collect();
    assert!(v.len() == N);
""", features="#![feature(binary_heap_drain_sorted)]\n")
    add("into_iter_sorted", heap(n) + """    let v: Vec<u8> = h.into_iter_sorted().collect();
    assert!(v.len() == N);
""", features="#![feature(binary_heap_into_iter_sorted)]\n")
    return out


def main():
    root = Path(sys.argv[1])
    for n in SIZES:
        for name, src in crates(n).items():
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "main.rs").write_text(src)


if __name__ == "__main__":
    main()
