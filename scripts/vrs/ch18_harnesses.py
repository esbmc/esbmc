#!/usr/bin/env python3
"""Write the Challenge 18 (`slice` iterators) harness crates for the native
Rust frontend, one directory per harness, each with a main.rs.

A harness builds an array of N nondeterministic `u8` (N in 4 and 8) and runs
the iterator under test over every slice length 0..=N (the length is a loop
counter, hence a constant in each iteration, so every loop bounded by it
unrolls). Part 1 of the challenge (the functions `iterator!` generates for
`Iter` and `IterMut`) is called through the public API: `len`, `is_empty`,
`as_slice`, `next`, `size_hint`, `count`, `nth`, `last`, `fold`, `for_each`,
`position`, `rposition`, `next_back`, `nth_back`. `advance_by` and
`advance_back_by` are unstable (`iter_advance_by`) and are probed by one crate
each. Part 2 covers `Windows`, `Chunks`, `ChunksMut`, `ChunksExact`,
`ChunksExactMut`, `RChunks`, `RChunksMut`, `RChunksExact`, `RChunksExactMut`
and `Split`: `next`, `nth`, `next_back`, `nth_back`, `last`. The spec is
written with indexing in safe Rust. The challenge requires unbounded
verification for a generic `T`; every crate here is bounded (N elements) and
monomorphic (`u8`), so no result solves the challenge. No code is copied from
core. These are not Kani's contracts: "expected" is the verdict the
specification gives. A directory name ending in `_fail` states a wrong
property and must read FAILED.

The `_unit` and `_aligned` crates iterate slices of zero-sized elements of any
length (at most 3 for the methods that loop).

usage: ch18_harnesses.py <output directory>
"""
import sys
from pathlib import Path

SIZES = [4, 8]


def arr(n, name="a"):
    return (f"    let mut {name}: [u8; {n}] = [" + ", ".join(["esbmc::any_u8()"] * n) + "];\n")


def ind(body, k):
    pad = " " * k
    return "".join(pad + l if l.strip() else l for l in body.splitlines(True))


def over_len(n, body, mutable=False):
    """Every slice length n. A mutable crate snapshots the array into `o`
    before each borrow, so its specification reads `o` and the final state
    is compared with it."""
    s = "&mut a[..n]" if mutable else "&a[..n]"
    pre = "let o = a;\n" if mutable else ""
    return (arr(n) + "    let mut n = 0;\n    while n <= N {\n" +
            ind(pre + f"let sa = {s};\n" + body, 8) + "        n += 1;\n    }\n")


def over_len_k(n, body, mutable=False, kmin=1):
    """Every slice length and every size/count k in kmin..=N+1; the slice is
    borrowed afresh for each k."""
    s = "&mut a[..n]" if mutable else "&a[..n]"
    pre = "let o = a;\n" if mutable else ""
    inner = (f"let mut k = {kmin};\nwhile k <= N + 1 {{\n" +
             ind(pre + f"let sa = {s};\n" + body, 4) + "    k += 1;\n}\n")
    return (arr(n) + "    let mut n = 0;\n    while n <= N {\n" + ind(inner, 8) +
            "        n += 1;\n    }\n")


def crates(n):
    out = {}

    def add(name, body, features=""):
        out[f"{name}_{n}"] = (f"{features}const N: usize = {n};\n\n"
                              f"fn main() {{\n{body}}}\n")

    # ------------------------------------------------------------- Part 1
    add(
        "iter_len",
        over_len(
            n, """let mut it = sa.iter();
let mut k = 0;
while k <= N {
    let rest = if k < n { n - k } else { 0 };
    assert!(it.len() == rest);
    it.next();
    k += 1;
}
"""))
    add("iter_len_fail",
        over_len(n, """let mut it = sa.iter();
it.next();
assert!(it.len() == n);
"""))
    add(
        "iter_as_slice",
        over_len(
            n, """let mut it = sa.iter();
let mut k = 0;
while k <= N {
    let s = it.as_slice();
    let rest = if k < n { n - k } else { 0 };
    assert!(s.len() == rest);
    let mut i = 0;
    while i < N {
        if i < rest {
            assert!(s[i] == a[k + i]);
        }
        i += 1;
    }
    it.next();
    k += 1;
}
"""))
    add(
        "iter_next",
        over_len(
            n, """let mut it = sa.iter();
let mut i = 0;
while i < N {
    let r = it.next();
    if i < n {
        assert!(r == Some(&a[i]));
    } else {
        assert!(r.is_none());
    }
    i += 1;
}
assert!(it.next().is_none());
"""))
    add(
        "iter_next_fail",
        over_len(
            n, """let mut it = sa.iter();
if n > 1 {
    it.next();
    assert!(it.next() == Some(&a[0]));
}
"""))
    add(
        "iter_next_back",
        over_len(
            n, """let mut it = sa.iter();
let mut i = 0;
while i < N {
    let r = it.next_back();
    if i < n {
        assert!(r == Some(&a[n - 1 - i]));
    } else {
        assert!(r.is_none());
    }
    i += 1;
}
"""))
    add(
        "iter_mixed_ends",
        over_len(
            n, """let mut it = sa.iter();
let mut lo = 0;
let mut hi = n;
let mut i = 0;
while i < N {
    if esbmc::any_bool() {
        let r = it.next();
        if lo < hi {
            assert!(r == Some(&a[lo]));
            lo += 1;
        } else {
            assert!(r.is_none());
        }
    } else {
        let r = it.next_back();
        if lo < hi {
            assert!(r == Some(&a[hi - 1]));
            hi -= 1;
        } else {
            assert!(r.is_none());
        }
    }
    assert!(it.len() == hi - lo);
    i += 1;
}
"""))
    add(
        "iter_size_hint",
        over_len(
            n, """let mut it = sa.iter();
assert!(it.size_hint() == (n, Some(n)));
it.next();
let rest = if n > 0 { n - 1 } else { 0 };
assert!(it.size_hint() == (rest, Some(rest)));
"""))
    add(
        "iter_count",
        over_len(
            n, """let mut it = sa.iter();
it.next();
let rest = if n > 0 { n - 1 } else { 0 };
assert!(it.count() == rest);
"""))
    add(
        "iter_nth",
        over_len_k(
            n, """let mut it = sa.iter();
let r = it.nth(k - 1);
if k - 1 < n {
    assert!(r == Some(&a[k - 1]));
    assert!(it.len() == n - k);
} else {
    assert!(r.is_none());
    assert!(it.len() == 0);
}
"""))
    add(
        "iter_nth_fail",
        over_len_k(
            n, """let mut it = sa.iter();
let r = it.nth(k - 1);
if k - 1 < n {
    assert!(r == Some(&a[k]));
}
"""))
    add(
        "iter_nth_back",
        over_len_k(
            n, """let mut it = sa.iter();
let r = it.nth_back(k - 1);
if k - 1 < n {
    assert!(r == Some(&a[n - k]));
    assert!(it.len() == n - k);
} else {
    assert!(r.is_none());
    assert!(it.len() == 0);
}
"""))
    add(
        "iter_last",
        over_len(
            n, """let r = sa.iter().last();
if n > 0 {
    assert!(r == Some(&a[n - 1]));
} else {
    assert!(r.is_none());
}
"""))
    add(
        "iter_fold",
        over_len(
            n, """let t = sa.iter().fold(0u32, |acc, x| acc + *x as u32);
let mut s = 0u32;
let mut i = 0;
while i < N {
    if i < n {
        s += a[i] as u32;
    }
    i += 1;
}
assert!(t == s);
"""))
    add(
        "iter_for_each",
        over_len(
            n, """let mut s = 0u32;
sa.iter().for_each(|x| s += *x as u32);
let mut e = 0u32;
let mut i = 0;
while i < N {
    if i < n {
        e += a[i] as u32;
    }
    i += 1;
}
assert!(s == e);
"""))
    add(
        "iter_position",
        over_len(
            n, """let t = esbmc::any_u8();
let r = sa.iter().position(|x| *x == t);
let mut e = None;
let mut i = 0;
while i < N {
    if i < n && e.is_none() && a[i] == t {
        e = Some(i);
    }
    i += 1;
}
assert!(r == e);
"""))
    add(
        "iter_position_fail",
        over_len(
            n, """let t = esbmc::any_u8();
let r = sa.iter().position(|x| *x == t);
if let Some(p) = r {
    assert!(p + 1 < n);
}
"""))
    add(
        "iter_rposition",
        over_len(
            n, """let t = esbmc::any_u8();
let r = sa.iter().rposition(|x| *x == t);
let mut e = None;
let mut i = 0;
while i < N {
    if i < n && a[i] == t {
        e = Some(i);
    }
    i += 1;
}
assert!(r == e);
"""))
    add(
        "iter_advance_by",
        over_len(n, """let mut it = sa.iter();
let _ = it.advance_by(2);
""", "#![feature(iter_advance_by)]\n"))
    add(
        "iter_advance_back_by",
        over_len(n, """let mut it = sa.iter();
let _ = it.advance_back_by(2);
""", "#![feature(iter_advance_by)]\n"))
    # IterMut
    add(
        "iter_mut_next",
        over_len(n,
                 """let mut it = sa.iter_mut();
let mut i = 0;
while i < N {
    match it.next() {
        Some(x) => {
            assert!(i < n);
            *x = x.wrapping_add(1);
        }
        None => assert!(i >= n),
    }
    i += 1;
}
let mut j = 0;
while j < N {
    if j < n {
        assert!(a[j] == o[j].wrapping_add(1));
    } else {
        assert!(a[j] == o[j]);
    }
    j += 1;
}
""",
                 mutable=True))
    add(
        "iter_mut_next_fail",
        over_len(n,
                 """let mut it = sa.iter_mut();
if let Some(x) = it.next() {
    *x = x.wrapping_add(1);
}
if n > 0 {
    assert!(a[0] == o[0]);
}
""",
                 mutable=True))
    add(
        "iter_mut_next_back",
        over_len(n,
                 """let mut it = sa.iter_mut();
if let Some(x) = it.next_back() {
    *x = x.wrapping_add(1);
}
let mut j = 0;
while j < N {
    if n > 0 && j == n - 1 {
        assert!(a[j] == o[j].wrapping_add(1));
    } else {
        assert!(a[j] == o[j]);
    }
    j += 1;
}
""",
                 mutable=True))
    add(
        "iter_mut_nth",
        over_len_k(n,
                   """let mut it = sa.iter_mut();
if let Some(x) = it.nth(k - 1) {
    assert!(k - 1 < n);
    *x = x.wrapping_add(1);
}
let mut j = 0;
while j < N {
    if k - 1 < n && j == k - 1 {
        assert!(a[j] == o[j].wrapping_add(1));
    } else {
        assert!(a[j] == o[j]);
    }
    j += 1;
}
""",
                   mutable=True))
    add(
        "iter_mut_nth_back",
        over_len_k(n,
                   """let mut it = sa.iter_mut();
if let Some(x) = it.nth_back(k - 1) {
    assert!(k - 1 < n);
    *x = x.wrapping_add(1);
}
let mut j = 0;
while j < N {
    if k - 1 < n && j == n - k {
        assert!(a[j] == o[j].wrapping_add(1));
    } else {
        assert!(a[j] == o[j]);
    }
    j += 1;
}
""",
                   mutable=True))
    add(
        "iter_mut_len_as_slice",
        over_len(n,
                 """let mut it = sa.iter_mut();
it.next();
let rest = if n > 0 { n - 1 } else { 0 };
assert!(it.len() == rest);
assert!(it.as_slice().len() == rest);
""",
                 mutable=True))
    add(
        "iter_mut_into_slice",
        over_len(n,
                 """let mut it = sa.iter_mut();
it.next();
let s = it.into_slice();
let rest = if n > 0 { n - 1 } else { 0 };
assert!(s.len() == rest);
if rest > 0 {
    s[0] = s[0].wrapping_add(1);
}
""",
                 mutable=True))
    add(
        "iter_mut_as_mut_slice",
        over_len(
            n,
            """let mut it = sa.iter_mut();
it.next();
let s = it.as_mut_slice();
let rest = if n > 0 { n - 1 } else { 0 };
assert!(s.len() == rest);
""",
            mutable=True,
        ))
    add(
        "iter_mut_fold",
        over_len(n,
                 """let t = sa.iter_mut().fold(0u32, |acc, x| acc + *x as u32);
let mut s = 0u32;
let mut i = 0;
while i < N {
    if i < n {
        s += a[i] as u32;
    }
    i += 1;
}
assert!(t == s);
""",
                 mutable=True))
    add(
        "iter_mut_position",
        over_len(n,
                 """let t = esbmc::any_u8();
let r = sa.iter_mut().position(|x| *x == t);
let mut e = None;
let mut i = 0;
while i < N {
    if i < n && e.is_none() && a[i] == t {
        e = Some(i);
    }
    i += 1;
}
assert!(r == e);
""",
                 mutable=True))
    add(
        "iter_mut_rposition",
        over_len(n,
                 """let t = esbmc::any_u8();
let r = sa.iter_mut().rposition(|x| *x == t);
let mut e = None;
let mut i = 0;
while i < N {
    if i < n && a[i] == t {
        e = Some(i);
    }
    i += 1;
}
assert!(r == e);
""",
                 mutable=True))
    add(
        "iter_mut_last",
        over_len(n,
                 """let r = sa.iter_mut().last();
if n > 0 {
    *r.unwrap() = 1;
    assert!(a[n - 1] == 1);
} else {
    assert!(r.is_none());
}
""",
                 mutable=True))
    add("iter_mut_for_each",
        over_len(n, """sa.iter_mut().for_each(|x| *x = x.wrapping_add(1));
""", mutable=True))

    # ------------------------------------------------------------- Part 2
    # Windows: window i is a[i..i+k], there are n+1-k of them when k <= n.
    win = """let cnt = if k <= n { n + 1 - k } else { 0 };
"""
    add(
        "windows_next",
        over_len_k(
            n, win + """let mut it = sa.windows(k);
let mut i = 0;
while i < N + 1 {
    let r = it.next();
    if i < cnt {
        let w = r.unwrap();
        assert!(w.len() == k);
        let mut j = 0;
        while j < k {
            assert!(w[j] == a[i + j]);
            j += 1;
        }
    } else {
        assert!(r.is_none());
    }
    i += 1;
}
"""))
    add(
        "windows_next_fail",
        over_len_k(
            n, win + """let mut it = sa.windows(k);
if cnt > 0 {
    let w = it.next().unwrap();
    assert!(w.len() == k + 1);
}
"""))
    add(
        "windows_nth",
        over_len_k(
            n, win + """let mut it = sa.windows(k);
let r = it.nth(1);
if 1 < cnt {
    let w = r.unwrap();
    assert!(w.len() == k);
    assert!(w[0] == a[1]);
} else {
    assert!(r.is_none());
}
"""))
    add(
        "windows_next_back",
        over_len_k(
            n, win + """let mut it = sa.windows(k);
let r = it.next_back();
if cnt > 0 {
    let w = r.unwrap();
    assert!(w.len() == k);
    assert!(w[0] == a[cnt - 1]);
    assert!(w[k - 1] == a[cnt - 1 + k - 1]);
} else {
    assert!(r.is_none());
}
"""))
    add(
        "windows_nth_back",
        over_len_k(
            n, win + """let mut it = sa.windows(k);
let r = it.nth_back(1);
if 1 < cnt {
    let w = r.unwrap();
    assert!(w.len() == k);
    assert!(w[0] == a[cnt - 2]);
} else {
    assert!(r.is_none());
}
"""))

    def chunk_family(name, call, exact, rev, mutable):
        """Drain the iterator front to back and check every chunk."""
        full = "n / k" if exact else "(n + k - 1) / k"
        # chunk index c (in iteration order) -> start, length in `a`
        if not rev:
            start = "c * k"
            length = ("k" if exact else "if (c + 1) * k <= n { k } else { n - c * k }")
        else:
            # rchunks: chunk c ends at n - c*k; start is max(0, end - k)
            if exact:
                start = "n - (c + 1) * k"
                length = "k"
            else:
                start = "if (c + 1) * k <= n { n - (c + 1) * k } else { 0 }"
                length = "if (c + 1) * k <= n { k } else { n - c * k }"
        ref = "o" if mutable else "a"
        src = f"""let it_cnt = {full};
let mut it = sa.{call}(k);
let mut c = 0;
while c < N + 1 {{
    let r = it.next();
    if c < it_cnt {{
        let w = r.unwrap();
        let st = {start};
        let ln = {length};
        assert!(w.len() == ln);
        let mut j = 0;
        while j < N {{
            if j < ln {{
                assert!(w[j] == {ref}[st + j]);
            }}
            j += 1;
        }}
    }} else {{
        assert!(r.is_none());
    }}
    c += 1;
}}
"""
        add(f"{name}_next", over_len_k(n, src, mutable))
        # next_back: the last chunk in iteration order
        src_b = f"""let it_cnt = {full};
let mut it = sa.{call}(k);
let r = it.next_back();
if it_cnt > 0 {{
    let w = r.unwrap();
    let c = it_cnt - 1;
    let st = {start};
    let ln = {length};
    assert!(w.len() == ln);
    let mut j = 0;
    while j < N {{
        if j < ln {{
            assert!(w[j] == {ref}[st + j]);
        }}
        j += 1;
    }}
}} else {{
    assert!(r.is_none());
}}
"""
        add(f"{name}_next_back", over_len_k(n, src_b, mutable))
        src_n = f"""let it_cnt = {full};
let mut it = sa.{call}(k);
let r = it.nth(1);
if 1 < it_cnt {{
    let w = r.unwrap();
    let c = 1;
    let st = {start};
    let ln = {length};
    assert!(w.len() == ln);
    if ln > 0 {{
        assert!(w[0] == {ref}[st]);
    }}
}} else {{
    assert!(r.is_none());
}}
"""
        add(f"{name}_nth", over_len_k(n, src_n, mutable))
        src_nb = f"""let it_cnt = {full};
let mut it = sa.{call}(k);
let r = it.nth_back(1);
if 1 < it_cnt {{
    let w = r.unwrap();
    let c = it_cnt - 2;
    let st = {start};
    let ln = {length};
    assert!(w.len() == ln);
    if ln > 0 {{
        assert!(w[0] == {ref}[st]);
    }}
}} else {{
    assert!(r.is_none());
}}
"""
        add(f"{name}_nth_back", over_len_k(n, src_nb, mutable))
        if not exact:
            src_l = f"""let it_cnt = {full};
let it = sa.{call}(k);
let r = it.last();
if it_cnt > 0 {{
    let w = r.unwrap();
    let c = it_cnt - 1;
    let ln = {length};
    assert!(w.len() == ln);
}} else {{
    assert!(r.is_none());
}}
"""
            add(f"{name}_last", over_len_k(n, src_l, mutable))

    chunk_family("chunks", "chunks", False, False, False)
    chunk_family("chunks_mut", "chunks_mut", False, False, True)
    chunk_family("chunks_exact", "chunks_exact", True, False, False)
    chunk_family("chunks_exact_mut", "chunks_exact_mut", True, False, True)
    chunk_family("rchunks", "rchunks", False, True, False)
    chunk_family("rchunks_mut", "rchunks_mut", False, True, True)
    chunk_family("rchunks_exact", "rchunks_exact", True, True, False)
    chunk_family("rchunks_exact_mut", "rchunks_exact_mut", True, True, True)

    add(
        "chunks_next_fail",
        over_len_k(
            n, """let mut it = sa.chunks(k);
if n > 0 {
    let w = it.next().unwrap();
    assert!(w.len() == k);
}
"""))
    add(
        "chunks_exact_remainder",
        over_len_k(
            n, """let it = sa.chunks_exact(k);
let r = it.remainder();
assert!(r.len() == n % k);
let mut j = 0;
while j < N {
    if j < r.len() {
        assert!(r[j] == a[n - n % k + j]);
    }
    j += 1;
}
"""))
    add(
        "rchunks_exact_remainder",
        over_len_k(
            n, """let it = sa.rchunks_exact(k);
let r = it.remainder();
assert!(r.len() == n % k);
let mut j = 0;
while j < N {
    if j < r.len() {
        assert!(r[j] == a[j]);
    }
    j += 1;
}
"""))
    add(
        "chunks_exact_mut_into_remainder",
        over_len_k(n,
                   """let it = sa.chunks_exact_mut(k);
let r = it.into_remainder();
assert!(r.len() == n % k);
""",
                   mutable=True))

    # Split: the elements equal to t separate the pieces. The specification
    # walks the array with a running start (or end) and scans for the next
    # separator, so no array is written at a symbolic index.
    def split_next_src(mt):
        return f"""let t = esbmc::any_u8();
let mut it = sa.{'split_mut' if mt else 'split'}(|x| *x == t);
let mut st = 0;
let mut done = false;
let mut c = 0;
while c < N + 2 {{
    let r = it.next();
    if done {{
        assert!(r.is_none());
    }} else {{
        let mut e = n;
        let mut i = N;
        while i > 0 {{
            i -= 1;
            if i >= st && i < n && @[i] == t {{
                e = i;
            }}
        }}
        let w = r.unwrap();
        assert!(w.len() == e - st);
        let mut j = 0;
        while j < N {{
            if j < w.len() {{
                assert!(w[j] == @[st + j]);
            }}
            j += 1;
        }}
        if e < n {{
            st = e + 1;
        }} else {{
            done = true;
        }}
    }}
    c += 1;
}}
"""

    def split_back_src(mt):
        return f"""let t = esbmc::any_u8();
let mut it = sa.{'split_mut' if mt else 'split'}(|x| *x == t);
let mut end = n;
let mut done = false;
let mut c = 0;
while c < N + 2 {{
    let r = it.next_back();
    if done {{
        assert!(r.is_none());
    }} else {{
        let mut s = 0;
        let mut i = 0;
        while i < N {{
            if i < end && @[i] == t {{
                s = i + 1;
            }}
            i += 1;
        }}
        let w = r.unwrap();
        assert!(w.len() == end - s);
        let mut j = 0;
        while j < N {{
            if j < w.len() {{
                assert!(w[j] == @[s + j]);
            }}
            j += 1;
        }}
        if s > 0 {{
            end = s - 1;
        }} else {{
            done = true;
        }}
    }}
    c += 1;
}}
"""

    def splitn_src(call, mt, rev):
        # two pieces: the first from the chosen end, the rest unsplit
        if not rev:
            return f"""let t = esbmc::any_u8();
let mut it = sa.{call}(2, |x| *x == t);
let mut e = n;
let mut i = N;
while i > 0 {{
    i -= 1;
    if i < n && @[i] == t {{
        e = i;
    }}
}}
let w = it.next().unwrap();
assert!(w.len() == e);
let r = it.next();
if e < n {{
    assert!(r.unwrap().len() == n - e - 1);
}} else {{
    assert!(r.is_none());
}}
assert!(it.next().is_none());
"""
        return f"""let t = esbmc::any_u8();
let mut it = sa.{call}(2, |x| *x == t);
let mut s = 0;
let mut i = 0;
while i < N {{
    if i < n && @[i] == t {{
        s = i + 1;
    }}
    i += 1;
}}
let w = it.next().unwrap();
assert!(w.len() == n - s);
let r = it.next();
if s > 0 {{
    assert!(r.unwrap().len() == s - 1);
}} else {{
    assert!(r.is_none());
}}
assert!(it.next().is_none());
"""

    def sp(src, mt):
        return src.replace("@", "o" if mt else "a")

    add("split_next", over_len(n, sp(split_next_src(False), False)))
    add(
        "split_next_fail",
        over_len(
            n,
            sp(split_next_src(False), False).replace("assert!(w.len() == e - st);",
                                                     "assert!(w.len() == e - st + 1);", 1)))
    add("split_next_back", over_len(n, sp(split_back_src(False), False)))
    add("split_mut_next", over_len(n, sp(split_next_src(True), True), True))
    add("split_mut_next_back", over_len(n, sp(split_back_src(True), True), True))
    add("splitn_next", over_len(n, sp(splitn_src("splitn", False, False), False)))
    add("rsplitn_next", over_len(n, sp(splitn_src("rsplitn", False, True), False)))
    add("splitn_mut_next", over_len(n, sp(splitn_src("splitn_mut", True, False), True), True))
    add("rsplitn_mut_next", over_len(n, sp(splitn_src("rsplitn_mut", True, True), True), True))
    # Unstable: probed once each
    add(
        "array_windows",
        over_len(n, """let mut it = sa.array_windows::<2>();
let _ = it.next();
""", "#![feature(array_windows)]\n"))
    return out


# Slices of zero-sized elements: any length up to `usize::MAX`, as no element
# occupies memory, or at most 3 for a method that loops. Each entry is the method,
# whether it loops, a setup, the specification and a wrong property.
ZERO_SIZED = (
    ("iter_next", False, "let mut it = s.iter();\nlet x = it.next();\n",
     "x.is_some() == (n > 0) && it.len() == n.saturating_sub(1)", "it.len() == n"),
    ("iter_next_back", False, "let mut it = s.iter();\nlet x = it.next_back();\n",
     "x.is_some() == (n > 0) && it.len() == n.saturating_sub(1)", "it.len() == n"),
    ("iter_nth", False, "let mut it = s.iter();\nlet x = it.nth(i);\n",
     "x.is_some() == (i < n) && it.len() == if i < n { n - i - 1 } else { 0 }",
     "x.is_some() == (i <= n)"),
    ("iter_nth_back", False, "let mut it = s.iter();\nlet x = it.nth_back(i);\n",
     "x.is_some() == (i < n) && it.len() == if i < n { n - i - 1 } else { 0 }",
     "x.is_some() == (i <= n)"),
    ("iter_len", False, "let it = s.iter();\n", "it.len() == n", "it.len() == 0"),
    ("iter_size_hint", False, "let it = s.iter();\n", "it.size_hint() == (n, Some(n))",
     "it.size_hint().0 == 0"),
    ("iter_count", False, "let c = s.iter().count();\n", "c == n", "c == 0"),
    ("iter_last", False, "let x = s.iter().last();\n", "x.is_some() == (n > 0)", "x.is_some()"),
    ("iter_as_slice", False, "let mut it = s.iter();\nit.next();\nlet t = it.as_slice();\n",
     "t.len() == n.saturating_sub(1)", "t.len() == n"),
    ("iter_fold", True, "let c = s.iter().fold(0, |c, _| c + 1);\n", "c == n", "c == 3"),
    ("iter_for_each", True, "let mut c = 0;\ns.iter().for_each(|_| c += 1);\n", "c == n", "c == 3"),
    ("iter_position", True, "let mut c = 0;\nlet x = s.iter().position(|_| {\n"
     "    c += 1;\n    c == 2\n});\n", "x == if n >= 2 { Some(1) } else { None }", "x.is_some()"),
    ("iter_rposition", True, "let mut c = 0;\nlet x = s.iter().rposition(|_| {\n"
     "    c += 1;\n    c == 2\n});\n", "x == if n >= 2 { Some(n - 2) } else { None }",
     "x.is_some()"),
    ("iter_mut_next", False, "let mut it = s.iter_mut();\nlet x = it.next();\n",
     "x.is_some() == (n > 0) && it.len() == n.saturating_sub(1)", "it.len() == n"),
    ("iter_mut_next_back", False, "let mut it = s.iter_mut();\nlet x = it.next_back();\n",
     "x.is_some() == (n > 0) && it.len() == n.saturating_sub(1)", "it.len() == n"),
    ("iter_mut_into_slice", False, "let mut it = s.iter_mut();\nit.next();\n"
     "let t = it.into_slice();\n", "t.len() == n.saturating_sub(1)", "t.len() == n"),
    ("chunks_next", False, "esbmc::assume(i > 0);\nlet x = s.chunks(i).next();\n",
     "x.map_or(0, |c| c.len()) == n.min(i)", "x.is_some()"),
    ("chunks_mut_next_back", False,
     "esbmc::assume(i == 2);\nlet x = s.chunks_mut(i).next_back();\n",
     "x.map_or(0, |c| c.len()) == if n == 0 { 0 } else { 2 - n % 2 }", "x.is_some()"),
    ("rchunks_next", False, "esbmc::assume(i > 0);\nlet x = s.rchunks(i).next();\n",
     "x.map_or(0, |c| c.len()) == n.min(i)", "x.is_some()"),
    ("windows_next", False, "esbmc::assume(i > 0);\nlet x = s.windows(i).next();\n",
     "x.is_some() == (i <= n)", "x.is_some()"),
)


def zero_sized_crates():
    out = {}
    for name, loops, setup, holds, wrong in ZERO_SIZED:
        for kind, element, declaration in (("unit", "()", ""),
                                           ("aligned", "Z", "#[repr(align(4))]\nstruct Z;\n\n")):
            for suffix, claim in (("", holds), ("_fail", wrong)):
                body = ("let n = esbmc::any_usize();\nlet i = esbmc::any_usize();\n" +
                        ("esbmc::assume(n <= 3);\n" if loops else "") +
                        f"let p = std::ptr::dangling_mut::<{element}>();\n"
                        f"let s: &mut [{element}] = "
                        "unsafe { std::slice::from_raw_parts_mut(p, n) };\n" + setup +
                        f"assert!({claim});\n")
                body = "".join(f"    {line}\n" for line in body.splitlines())
                out[f"{name}_{kind}{suffix}"] = f"{declaration}fn main() {{\n{body}}}\n"
    return out


def main():
    root = Path(sys.argv[1])
    for size in [*SIZES, None]:
        for name, src in (crates(size) if size else zero_sized_crates()).items():
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "main.rs").write_text(src)


if __name__ == "__main__":
    main()
