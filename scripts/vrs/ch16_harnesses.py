#!/usr/bin/env python3
"""Write the Challenge 16 (iterator adapters) harness crates for the native
Rust frontend, one directory per harness, each with a main.rs.

A harness iterates arrays of N elements (N in 4 and 8) of nondeterministic
`u8` through `core`'s adapters (`Zip`, `Map`, `Copied`, `Cloned`, `Enumerate`,
`Fuse`, `Skip`, `Take`, `StepBy`, `Filter`, `FilterMap`, `Rev`) and asserts the
result against a specification written with indexing in safe Rust. Through the
public API the adapters reach the functions of the challenge's tables (`next`,
`nth`, `next_back`, `fold`, `spec_fold`, `spec_for_each`, `original_step`,
`__iterator_get_unchecked` and `get_unchecked` of `Zip` over slice iterators).
The unstable adapters (`array_chunks`, `map_windows`, `next_chunk`) are probed
by one crate each to record the construct the frontend stops at. No code is
copied from core. The bound N is a bound: the challenge requires unbounded
verification, so every result here is for sequences of at most N elements, and
no result solves the challenge. These are not Kani's contracts: "expected" is
the verdict the specification gives. A directory name ending in `_fail` must
read FAILED.

usage: ch16_harnesses.py <output directory>
"""
import sys
from pathlib import Path

SIZES = [4, 8]


def arr(n, name="a"):
    return f"    let {name}: [u8; {n}] = [" + ", ".join(["esbmc::any_u8()"] * n) + "];\n"


def cut(n, name="a", var="n"):
    return (f"    let {var} = esbmc::any_usize();\n"
            f"    esbmc::assume({var} <= {n});\n"
            f"    let s{name} = &{name}[..{var}];\n")


def crates(n):
    out = {}

    def add(name, body, features="", extra=""):
        out[f"{name}_{n}"] = f"{features}{extra}fn main() {{\n{body}}}\n"

    # Zip: next, nth, next_back, fold over two slices of different lengths
    two = arr(n, "a") + arr(n, "b") + cut(n, "a", "m") + cut(n, "b", "k")
    add("zip_next", two + """    let mut it = sa.iter().zip(sb.iter());
    let l = if m < k { m } else { k };
    let mut i = 0;
    while i < l {
        let (x, y) = it.next().unwrap();
        assert!(*x == a[i] && *y == b[i]);
        i += 1;
    }
    assert!(it.next().is_none());
""")
    add("zip_next_fail", two + """    let mut it = sa.iter().zip(sb.iter());
    let l = if m < k { m } else { k };
    let mut i = 0;
    while i < l {
        let (x, y) = it.next().unwrap();
        assert!(*x == a[i] && *y == b[i]);
        i += 1;
    }
    assert!(it.next().is_some());
""")
    add("zip_nth", two + """    let j = esbmc::any_usize();
    let l = if m < k { m } else { k };
    match sa.iter().zip(sb.iter()).nth(j) {
        Some((x, y)) => {
            assert!(j < l);
            assert!(*x == a[j] && *y == b[j]);
        }
        None => assert!(j >= l),
    }
""")
    add("zip_nth_fail", two + """    let j = esbmc::any_usize();
    let l = if m < k { m } else { k };
    match sa.iter().zip(sb.iter()).nth(j) {
        Some((x, y)) => assert!(*x == a[j] && *y == b[j] && j < l),
        None => assert!(j > l),
    }
""")
    add("zip_next_back", two + """    let mut it = sa.iter().zip(sb.iter());
    let l = if m < k { m } else { k };
    let mut i = l;
    while i > 0 {
        i -= 1;
        let (x, y) = it.next_back().unwrap();
        assert!(*x == a[i] && *y == b[i]);
    }
    assert!(it.next_back().is_none());
""")
    add("zip_next_back_fail", two + """    let mut it = sa.iter().zip(sb.iter());
    let l = if m < k { m } else { k };
    let mut i = l;
    while i > 0 {
        i -= 1;
        let (x, y) = it.next_back().unwrap();
        assert!(*x == b[i] && *y == a[i] && i == 0);
    }
""")
    add("zip_fold", two + """    let l = if m < k { m } else { k };
    let sum = sa.iter().zip(sb.iter()).fold(0u32, |acc, (x, y)| acc + *x as u32 * *y as u32);
    let mut want = 0u32;
    let mut i = 0;
    while i < l {
        want += a[i] as u32 * b[i] as u32;
        i += 1;
    }
    assert!(sum == want);
""")
    add("zip_fold_fail", two + """    let sum = sa.iter().zip(sb.iter()).fold(0u32, |acc, (x, y)| acc + *x as u32 * *y as u32);
    let mut want = 0u32;
    let mut i = 0;
    while i < m {
        want += a[i] as u32 * b[i] as u32;
        i += 1;
    }
    assert!(sum == want);
""")
    add("zip_len", two + """    let it = sa.iter().zip(sb.iter());
    let l = if m < k { m } else { k };
    assert!(it.len() == l);
    assert!(it.size_hint() == (l, Some(l)));
""")

    one = arr(n) + cut(n)
    # Map / Copied / Cloned / Enumerate
    add("map_next", one + """    let mut it = sa.iter().map(|x| *x as u16 + 1);
    let mut i = 0;
    while i < n {
        assert!(it.next() == Some(a[i] as u16 + 1));
        i += 1;
    }
    assert!(it.next().is_none());
""")
    add("map_next_fail", one + """    let mut it = sa.iter().map(|x| *x as u16 + 1);
    let mut i = 0;
    while i < n {
        assert!(it.next() == Some(a[i] as u16));
        i += 1;
    }
""")
    add("map_fold", one + """    let t = sa.iter().map(|x| *x as u32).fold(0u32, |acc, x| acc + x);
    let mut want = 0u32;
    let mut i = 0;
    while i < n {
        want += a[i] as u32;
        i += 1;
    }
    assert!(t == want);
""")
    add("copied_next", one + """    let mut it = sa.iter().copied();
    let mut i = 0;
    while i < n {
        assert!(it.next() == Some(a[i]));
        i += 1;
    }
    assert!(it.next().is_none());
""")
    add("copied_fail", one + """    let mut it = sa.iter().copied();
    assert!(it.next() == Some(a[0]));
""")
    add("copied_next_back", one + """    let mut it = sa.iter().copied();
    let mut i = n;
    while i > 0 {
        i -= 1;
        assert!(it.next_back() == Some(a[i]));
    }
    assert!(it.next_back().is_none());
""")
    add("cloned_next", one + """    let mut it = sa.iter().cloned();
    let mut i = 0;
    while i < n {
        assert!(it.next() == Some(a[i]));
        i += 1;
    }
    assert!(it.next().is_none());
""")
    add("enumerate_next", one + """    let mut it = sa.iter().enumerate();
    let mut i = 0;
    while i < n {
        let (j, x) = it.next().unwrap();
        assert!(j == i && *x == a[i]);
        i += 1;
    }
    assert!(it.next().is_none());
""")
    add("enumerate_next_fail", one + """    let mut it = sa.iter().enumerate();
    let mut i = 0;
    while i < n {
        let (j, x) = it.next().unwrap();
        assert!(j == i + 1 && *x == a[i]);
        i += 1;
    }
""")
    add("enumerate_nth", one + """    let j = esbmc::any_usize();
    match sa.iter().enumerate().nth(j) {
        Some((i, x)) => {
            assert!(i == j && j < n && *x == a[j]);
        }
        None => assert!(j >= n),
    }
""")
    add("enumerate_next_back", one + """    let mut it = sa.iter().enumerate();
    let mut i = n;
    while i > 0 {
        i -= 1;
        let (j, x) = it.next_back().unwrap();
        assert!(j == i && *x == a[i]);
    }
""")
    # Fuse
    add("fuse_next", one + """    let mut it = sa.iter().fuse();
    let mut i = 0;
    while i < n {
        assert!(it.next() == Some(&a[i]));
        i += 1;
    }
    assert!(it.next().is_none());
    assert!(it.next().is_none());
""")
    # Skip
    add("skip_next", one + """    let j = esbmc::any_usize();
    esbmc::assume(j <= n);
    let mut it = sa.iter().skip(j);
    let mut i = j;
    while i < n {
        assert!(it.next() == Some(&a[i]));
        i += 1;
    }
    assert!(it.next().is_none());
""")
    add("skip_next_fail", one + """    let j = esbmc::any_usize();
    let mut it = sa.iter().skip(j);
    if n > 0 {
        assert!(it.next() == Some(&a[j]));
    }
""")
    add("skip_nth", one + """    let j = esbmc::any_usize();
    esbmc::assume(j <= n);
    let k = esbmc::any_usize();
    esbmc::assume(k <= n);
    match sa.iter().skip(j).nth(k) {
        Some(x) => {
            assert!(j + k < n);
            assert!(*x == a[j + k]);
        }
        None => assert!(j + k >= n),
    }
""")
    # Take: spec_fold and spec_for_each
    add("take_fold", one + """    let j = esbmc::any_usize();
    esbmc::assume(j <= n + 2);
    let t = sa.iter().take(j).fold(0u32, |acc, x| acc + *x as u32);
    let l = if j < n { j } else { n };
    let mut want = 0u32;
    let mut i = 0;
    while i < l {
        want += a[i] as u32;
        i += 1;
    }
    assert!(t == want);
""")
    add("take_fold_fail", one + """    let j = esbmc::any_usize();
    esbmc::assume(j <= n + 2);
    let t = sa.iter().take(j).fold(0u32, |acc, x| acc + *x as u32);
    let mut want = 0u32;
    let mut i = 0;
    while i < j {
        want += a[i] as u32;
        i += 1;
    }
    assert!(t == want);
""")
    add("take_for_each", one + """    let j = esbmc::any_usize();
    esbmc::assume(j <= n + 2);
    let mut c = 0usize;
    sa.iter().take(j).for_each(|_| c += 1);
    assert!(c == if j < n { j } else { n });
""")
    add("take_next", one + """    let j = esbmc::any_usize();
    esbmc::assume(j <= n + 2);
    let mut it = sa.iter().take(j);
    let l = if j < n { j } else { n };
    let mut i = 0;
    while i < l {
        assert!(it.next() == Some(&a[i]));
        i += 1;
    }
    assert!(it.next().is_none());
""")
    # StepBy
    add("step_by_next", one + """    let st = esbmc::any_usize();
    esbmc::assume(st >= 1 && st <= n + 1);
    let mut it = sa.iter().step_by(st);
    let mut i = 0;
    while i < n {
        assert!(it.next() == Some(&a[i]));
        i += st;
    }
    assert!(it.next().is_none());
""")
    add("step_by_fail", one + """    let st = esbmc::any_usize();
    esbmc::assume(st >= 1 && st <= n + 1);
    let mut it = sa.iter().step_by(st);
    if n > 1 {
        assert!(it.next() == Some(&a[0]));
        assert!(it.next() == Some(&a[1]));
    }
""")
    add("step_by_range", """    let st = esbmc::any_usize();
    esbmc::assume(st >= 1 && st <= 10);
    let hi = esbmc::any_usize();
    esbmc::assume(hi <= %d);
    let mut c = 0usize;
    for _ in (0..hi).step_by(st) {
        c += 1;
    }
    assert!(c == (hi + st - 1) / st);
""" % (n * 2))
    add("step_by_panic_fail", """    let st = esbmc::any_usize();
    let _ = (0..%d).step_by(st);
""" % n)
    # Filter / FilterMap
    add("filter_count", one + """    let t = esbmc::any_u8();
    let c = sa.iter().filter(|x| **x > t).count();
    let mut want = 0usize;
    let mut i = 0;
    while i < n {
        if a[i] > t {
            want += 1;
        }
        i += 1;
    }
    assert!(c == want);
""")
    add("filter_next", one + """    let t = esbmc::any_u8();
    let mut it = sa.iter().filter(|x| **x > t);
    let mut i = 0;
    while i < n {
        if a[i] > t {
            assert!(it.next() == Some(&a[i]));
        }
        i += 1;
    }
    assert!(it.next().is_none());
""")
    add("filter_fail", one + """    let t = esbmc::any_u8();
    assert!(sa.iter().filter(|x| **x > t).count() == n);
""")
    add("filter_map_next", one + """    let mut it = sa.iter().filter_map(|x| if *x % 2 == 0 { Some(*x / 2) } else { None });
    let mut i = 0;
    while i < n {
        if a[i] % 2 == 0 {
            assert!(it.next() == Some(a[i] / 2));
        }
        i += 1;
    }
    assert!(it.next().is_none());
""")
    # Rev / chained adapters
    add("rev_zip_enumerate", two + """    let l = if m < k { m } else { k };
    let mut it = sa.iter().zip(sb.iter()).enumerate().skip(1).step_by(2);
    let mut i = 1;
    while i < l {
        let (j, (x, y)) = it.next().unwrap();
        assert!(j == i && *x == a[i] && *y == b[i]);
        i += 2;
    }
    assert!(it.next().is_none());
""")
    # Unstable adapters: record the stopping construct
    add("array_chunks_probe", one + """    let mut it = sa.iter().array_chunks::<2>();
    let mut i = 0;
    while let Some(c) = it.next() {
        assert!(*c[0] == a[i] && *c[1] == a[i + 1]);
        i += 2;
    }
    assert!(i == n - n % 2);
""", features="#![feature(iter_array_chunks)]\n")
    add("map_windows_probe", one + """    let mut c = 0usize;
    for [x, y] in sa.iter().map_windows(|[x, y]: &[&u8; 2]| [**x, **y]) {
        assert!(x == a[c] && y == a[c + 1]);
        c += 1;
    }
    assert!(c == if n > 0 { n - 1 } else { 0 });
""", features="#![feature(iter_map_windows)]\n")
    add("next_chunk_probe", one + """    let mut it = sa.iter().filter(|x| **x != 0);
    let r = it.next_chunk::<2>();
    if let Ok([x, y]) = r {
        assert!(*x != 0 && *y != 0);
    }
""", features="#![feature(iter_next_chunk)]\n")
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    for n in SIZES:
        for name, text in crates(n).items():
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "main.rs").write_text(text)


if __name__ == "__main__":
    main()
