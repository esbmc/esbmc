#!/usr/bin/env python3
"""Write the Challenge 17 (`slice`) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

A harness builds an array of N nondeterministic bytes (N in 4 and 8), a slice
`s = &mut a[..n]` of nondeterministic length 0..=N, calls the public
`core::slice` method on it and asserts the specification in safe Rust. The
challenge asks for unbounded proofs for a generic `T`; these crates are
bounded (slices of at most N bytes) and monomorphic (`u8`, plus `[u8; 2]` for
`as_flattened`), so a result is a result for those slices only.

The functions of the challenge's two tables are covered except `as_simd`,
`as_simd_mut` and `partition_dedup_by` (unstable features behind `portable_simd`
and `slice_partition_dedup`). A `_fail` crate drops one precondition of an
unsafe function (so core's `assert_unsafe_precondition!` must report it) or
states a wrong property of a safe one. `align_to_from_*` walk the three parts
of 8 or 16 bytes at each distance from an aligned address. No code is copied from core. These are
not Kani's contracts and the set is not Kani's: "expected" is the challenge
text's verdict.

usage: ch17_harnesses.py <output directory>
"""
import sys
from pathlib import Path

SIZES = [4, 8]

PRELUDE = """\
const N: usize = {n};

// Loops run to the constant N and test `i < len` inside: a loop bounded by a
// symbolic length does not terminate under symbolic execution.
fn same(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < N {
        if i < a.len() && a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

fn copy_of(s: &[u8]) -> [u8; {n}] {
    let mut c = [0u8; {n}];
    let mut i = 0;
    while i < N {
        if i < s.len() {
            c[i] = s[i];
        }
        i += 1;
    }
    c
}
"""

SETUP = """    let mut a: [u8; {n}] = [{init}];
    let n = esbmc::any_usize();
    esbmc::assume(n <= {n});
    let s = &mut a[..n];
    let o = copy_of(s);
    let o = &o[..n];
"""


def harness(n, body, features=""):
    pre = PRELUDE.replace("{n}", str(n))
    init = ", ".join(["esbmc::any_u8()"] * n)
    setup = SETUP.replace("{n}", str(n)).replace("{init}", init)
    return f"{features}{pre}\nfn main() {{\n{setup}{body}}}\n"


def crates(n):
    out = {}

    def add(name, body, features=""):
        out[f"{name}_{n}"] = harness(n, body, features)

    idx = """    let i = esbmc::any_usize();
    esbmc::assume(i < s.len());
"""
    add("get_unchecked", idx + """    assert!(unsafe { *s.get_unchecked(i) } == o[i]);
""")
    add("get_unchecked_fail", """    let i = esbmc::any_usize();
    esbmc::assume(i <= s.len());
    let _ = unsafe { *s.get_unchecked(i) };
""")
    rng = """    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i <= j && j <= s.len());
"""
    add("get_unchecked_range", rng + """    let t = unsafe { s.get_unchecked(i..j) };
    assert!(t.len() == j - i);
    assert!(same(t, &o[i..j]));
""")
    add("get_unchecked_range_fail", """    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i <= j && j <= s.len() + 1);
    let _ = unsafe { s.get_unchecked(i..j) };
""")
    add("get_unchecked_mut", idx + """    unsafe { *s.get_unchecked_mut(i) = 7 };
    assert!(s[i] == 7);
""")
    add("get_unchecked_mut_fail", """    let i = esbmc::any_usize();
    esbmc::assume(i <= s.len());
    unsafe { *s.get_unchecked_mut(i) = 7 };
""")
    add("swap_unchecked", """    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i < s.len() && j < s.len());
    unsafe { s.swap_unchecked(i, j) };
    assert!(s[i] == o[j] && s[j] == o[i]);
""", features="#![feature(slice_swap_unchecked)]\n")
    add("swap_unchecked_fail", """    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i <= s.len() && j <= s.len());
    unsafe { s.swap_unchecked(i, j) };
""", features="#![feature(slice_swap_unchecked)]\n")
    mid = """    let m = esbmc::any_usize();
    esbmc::assume(m <= s.len());
"""
    add("split_at_unchecked", mid + """    let (l, r) = unsafe { s.split_at_unchecked(m) };
    assert!(l.len() == m && r.len() == o.len() - m);
    assert!(same(l, &o[..m]) && same(r, &o[m..]));
""")
    add("split_at_unchecked_fail", """    let m = esbmc::any_usize();
    esbmc::assume(m <= s.len() + 1);
    let _ = unsafe { s.split_at_unchecked(m) };
""")
    add("split_at_mut_unchecked", mid + """    let (l, r) = unsafe { s.split_at_mut_unchecked(m) };
    assert!(l.len() == m && r.len() == o.len() - m);
    if m > 0 {
        l[0] = 7;
    }
    if m < o.len() {
        r[0] = 9;
    }
""")
    add("split_at_mut_unchecked_fail", """    let m = esbmc::any_usize();
    esbmc::assume(m <= s.len() + 1);
    let _ = unsafe { s.split_at_mut_unchecked(m) };
""")
    add("split_at_checked", """    let m = esbmc::any_usize();
    match s.split_at_checked(m) {
        Some((l, r)) => {
            assert!(m <= o.len());
            assert!(same(l, &o[..m]) && same(r, &o[m..]));
        }
        None => assert!(m > o.len()),
    }
""")
    add("split_at_checked_fail", """    let m = esbmc::any_usize();
    assert!(s.split_at_checked(m).is_some());
""")
    add("split_at_mut_checked", """    let m = esbmc::any_usize();
    match s.split_at_mut_checked(m) {
        Some((l, r)) => {
            assert!(m <= o.len());
            assert!(l.len() == m && r.len() == o.len() - m);
        }
        None => assert!(m > o.len()),
    }
""")
    add("split_at_mut_checked_fail", """    let m = esbmc::any_usize();
    assert!(s.split_at_mut_checked(m).is_some());
""")
    add("first_chunk", """    match s.first_chunk::<2>() {
        Some(c) => assert!(o.len() >= 2 && c[0] == o[0] && c[1] == o[1]),
        None => assert!(o.len() < 2),
    }
""")
    add("first_chunk_fail", """    assert!(s.first_chunk::<2>().is_some());
""")
    add("first_chunk_mut", """    match s.first_chunk_mut::<2>() {
        Some(c) => {
            c[0] = 7;
            assert!(o.len() >= 2);
        }
        None => assert!(o.len() < 2),
    }
""")
    add("first_chunk_mut_fail", """    assert!(s.first_chunk_mut::<2>().is_some());
""")
    add("last_chunk", """    match s.last_chunk::<2>() {
        Some(c) => assert!(o.len() >= 2 && c[0] == o[o.len() - 2] && c[1] == o[o.len() - 1]),
        None => assert!(o.len() < 2),
    }
""")
    add("last_chunk_fail", """    assert!(s.last_chunk::<2>().is_some());
""")
    add("last_chunk_mut", """    match s.last_chunk_mut::<2>() {
        Some(c) => {
            c[1] = 7;
            assert!(o.len() >= 2);
        }
        None => assert!(o.len() < 2),
    }
""")
    add("last_chunk_mut_fail", """    assert!(s.last_chunk_mut::<2>().is_some());
""")
    add("split_first_chunk", """    match s.split_first_chunk::<2>() {
        Some((c, r)) => {
            assert!(o.len() >= 2 && c[0] == o[0] && c[1] == o[1]);
            assert!(same(r, &o[2..]));
        }
        None => assert!(o.len() < 2),
    }
""")
    add("split_first_chunk_fail", """    assert!(s.split_first_chunk::<2>().is_some());
""")
    add("split_first_chunk_mut", """    match s.split_first_chunk_mut::<2>() {
        Some((c, r)) => {
            c[0] = 7;
            assert!(o.len() >= 2 && r.len() == o.len() - 2);
        }
        None => assert!(o.len() < 2),
    }
""")
    add("split_first_chunk_mut_fail", """    assert!(s.split_first_chunk_mut::<2>().is_some());
""")
    add("split_last_chunk", """    match s.split_last_chunk::<2>() {
        Some((r, c)) => {
            assert!(o.len() >= 2 && c[0] == o[o.len() - 2] && c[1] == o[o.len() - 1]);
            assert!(same(r, &o[..o.len() - 2]));
        }
        None => assert!(o.len() < 2),
    }
""")
    add("split_last_chunk_fail", """    assert!(s.split_last_chunk::<2>().is_some());
""")
    add("split_last_chunk_mut", """    match s.split_last_chunk_mut::<2>() {
        Some((r, c)) => {
            c[1] = 7;
            assert!(o.len() >= 2 && r.len() == o.len() - 2);
        }
        None => assert!(o.len() < 2),
    }
""")
    add("split_last_chunk_mut_fail", """    assert!(s.split_last_chunk_mut::<2>().is_some());
""")
    add("reverse", """    s.reverse();
    let mut i = 0;
    while i < N {
        if i < s.len() {
            assert!(s[i] == o[o.len() - 1 - i]);
        }
        i += 1;
    }
""")
    add("reverse_fail", """    s.reverse();
    assert!(same(s, o));
""")
    add("rotate_left", mid + """    s.rotate_left(m);
    let mut i = 0;
    while i < N {
        if i < s.len() {
            assert!(s[i] == o[(i + m) % o.len()]);
        }
        i += 1;
    }
""")
    add("rotate_left_fail", """    let m = esbmc::any_usize();
    s.rotate_left(m);
""")
    add("rotate_right", mid + """    s.rotate_right(m);
    let mut i = 0;
    while i < N {
        if i < s.len() {
            assert!(s[(i + m) % o.len()] == o[i]);
        }
        i += 1;
    }
""")
    add("rotate_right_fail", """    let m = esbmc::any_usize();
    s.rotate_right(m);
""")
    add("copy_from_slice", """    let mut b = [0u8; {n}];
    let d = &mut b[..n];
    d.copy_from_slice(&*s);
    assert!(same(d, o));
""".replace("{n}", str(n)))
    add("copy_from_slice_fail", """    esbmc::assume(n < {n});
    let mut b = [0u8; {n}];
    let d = &mut b[..n + 1];
    d.copy_from_slice(&*s);
""".replace("{n}", str(n)))
    add("copy_within", """    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    let d = esbmc::any_usize();
    esbmc::assume(i <= j && j <= s.len() && d <= s.len() - (j - i));
    s.copy_within(i..j, d);
    let mut k = 0;
    while k < N {
        if k < j - i {
            assert!(s[d + k] == o[i + k]);
        }
        k += 1;
    }
""")
    add("copy_within_fail", """    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    let d = esbmc::any_usize();
    esbmc::assume(i <= j && j <= s.len());
    s.copy_within(i..j, d);
""")
    add("swap_with_slice", """    let mut b = [5u8; {n}];
    let d = &mut b[..n];
    s.swap_with_slice(d);
    assert!(same(d, o));
    let mut i = 0;
    while i < N {
        if i < s.len() {
            assert!(s[i] == 5);
        }
        i += 1;
    }
""".replace("{n}", str(n)))
    add("swap_with_slice_fail", """    esbmc::assume(n < {n});
    let mut b = [0u8; {n}];
    let d = &mut b[..n + 1];
    s.swap_with_slice(d);
""".replace("{n}", str(n)))
    add("binary_search_by", """    let k = esbmc::any_u8();
    match s.binary_search_by(|x| x.cmp(&k)) {
        Ok(p) => assert!(p < o.len() && s[p] == k),
        Err(p) => assert!(p <= o.len()),
    }
""")
    add("binary_search_by_fail", """    let k = esbmc::any_u8();
    assert!(s.binary_search_by(|x| x.cmp(&k)).is_ok());
""")
    add("as_chunks", """    let (c, r) = s.as_chunks::<2>();
    assert!(c.len() * 2 + r.len() == o.len() && r.len() < 2);
    if c.len() > 0 {
        assert!(c[0][0] == o[0] && c[0][1] == o[1]);
    }
""")
    add("as_chunks_fail", """    let (c, r) = s.as_chunks::<2>();
    assert!(r.len() == 0);
""")
    add("as_chunks_mut", """    let (c, r) = s.as_chunks_mut::<2>();
    assert!(c.len() * 2 + r.len() == o.len() && r.len() < 2);
    if c.len() > 0 {
        c[0][0] = 7;
    }
""")
    add("as_rchunks", """    let (r, c) = s.as_rchunks::<2>();
    assert!(c.len() * 2 + r.len() == o.len() && r.len() < 2);
    if c.len() > 0 {
        assert!(c[c.len() - 1][1] == o[o.len() - 1]);
    }
""")
    add("as_chunks_unchecked", """    esbmc::assume(s.len() % 2 == 0);
    let c = unsafe { s.as_chunks_unchecked::<2>() };
    assert!(c.len() * 2 == o.len());
""")
    add("as_chunks_unchecked_fail", """    let c = unsafe { s.as_chunks_unchecked::<2>() };
""")
    add("as_chunks_unchecked_mut", """    esbmc::assume(s.len() % 2 == 0);
    let c = unsafe { s.as_chunks_unchecked_mut::<2>() };
    assert!(c.len() * 2 == o.len());
""")
    add("as_flattened", """    let mut b = [[0u8; 2]; {h}];
    let t = &mut b[..n / 2];
    let f = t.as_flattened();
    assert!(f.len() == 2 * (n / 2));
""".replace("{h}", str(n // 2)))
    add("as_flattened_mut", """    let mut b = [[0u8; 2]; {h}];
    let t = &mut b[..n / 2];
    let f = t.as_flattened_mut();
    assert!(f.len() == 2 * (n / 2));
    if f.len() > 0 {
        f[0] = 7;
        assert!(t[0][0] == 7);
    }
""".replace("{h}", str(n // 2)))
    add("align_to", """    let (p, m, q) = unsafe { s.align_to::<u16>() };
    assert!(p.len() + 2 * m.len() + q.len() == o.len());
""")
    add("align_to_mut", """    let (p, m, q) = unsafe { s.align_to_mut::<u16>() };
    assert!(p.len() + 2 * m.len() + q.len() == o.len());
""")
    add("get_disjoint_mut", """    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    match s.get_disjoint_mut([i, j]) {
        Ok([x, y]) => {
            assert!(i < o.len() && j < o.len() && i != j);
            *x = 7;
            *y = 9;
            assert!(s[i] == 7 && s[j] == 9);
        }
        Err(_) => assert!(i >= o.len() || j >= o.len() || i == j),
    }
""")
    add("get_disjoint_mut_fail", """    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    assert!(s.get_disjoint_mut([i, j]).is_ok());
""")
    add("get_disjoint_unchecked_mut", """    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i < s.len() && j < s.len() && i != j);
    let [x, y] = unsafe { s.get_disjoint_unchecked_mut([i, j]) };
    *x = 7;
    *y = 9;
    assert!(s[i] == 7 && s[j] == 9);
""")
    add("get_disjoint_unchecked_mut_fail", """    let i = esbmc::any_usize();
    let j = esbmc::any_usize();
    esbmc::assume(i < s.len() && j < s.len());
    let [x, y] = unsafe { s.get_disjoint_unchecked_mut([i, j]) };
    *x = 7;
    *y = 9;
""")
    return out


# The address is `start` bytes above a multiple of 4, so the parts have known lengths.
ALIGNED = """#[repr(align(4))]
struct Aligned([u8; {size}]);

fn main() {{
    let v: [u8; 4] = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut a = Aligned([v[0]; {size}]);
    for i in 0..{size} {{
        a.0[i] = v[i % 4];
    }}
    let s = &mut a.0[{start}..];
    let (head, body, tail) = unsafe {{ s.{method}::<u32>() }};
    let mut n = {start};
    for &b in head.iter() {{
        assert!(b == v[n % 4]);
        n += 1;
    }}
    for &w in body.iter() {{
        assert!(w == u32::from_ne_bytes(v));
        n += 4;
    }}
    assert!(n == {end} && tail.is_empty());
}}
"""


def aligned_crates(size):
    out = {}
    for method in ("align_to", "align_to_mut"):
        for start in range(4):
            for suffix, end in (("", size), ("_fail", size + 1)):
                out[f"{method}_from_{start}{suffix}_{size}"] = ALIGNED.format(
                    size=size, start=start, method=method, end=end)
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    count = 0
    for n in SIZES:
        for name, text in {**crates(n), **aligned_crates(2 * n)}.items():
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "main.rs").write_text(text)
            count += 1
    print(f"wrote {count} crates under {root}")


if __name__ == "__main__":
    main()
