#!/usr/bin/env python3
"""Write the Challenge 22 (`str` iterators) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

A harness builds a nondeterministic byte array of N bytes (N in 4 and 8), takes
a prefix of nondeterministic length, assumes it is valid UTF-8 through
`core::str::from_utf8`, and calls the public iterator of `core::str` on the
resulting `&str`. The specification is stated in safe Rust over the bytes: the
`char` returned by `next` re-encodes (`encode_utf8`) to the bytes it consumed,
and `as_str` returns the bytes not yet consumed. The bound N is a bound: the
challenge requires unbounded proofs ("it must hold for str of arbitrary
length"), so a result here is a result for strings of at most N bytes and is
not a solution of the challenge.

Iterators: `Chars` (`next`, `next_back`, `nth`, `as_str`, `count`, `last`,
`rev`), `Split` and `SplitInclusive` with a `char` pattern (`SplitInternal`),
`Matches`, `MatchIndices` (`MatchesInternal`, `MatchIndicesInternal`),
`SplitAsciiWhitespace`, `Bytes`, `CharIndices`, `Lines`. No code is copied from
core. These are not Kani's contracts and the set is not Kani's: "expected" is
the challenge text's verdict. Each directory name ends in `_fail` when the
harness must read FAILED.

usage: ch22_harnesses.py <output directory>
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
"""

SETUP = """    let a: [u8; {n}] = [{init}];
    let n = esbmc::any_usize();
    esbmc::assume(n <= {n});
    let s: &str = match core::str::from_utf8(&a[..n]) {{
        Ok(s) => s,
        Err(_) => {{
            esbmc::assume(false);
            return;
        }}
    }};
    let b = s.as_bytes();
"""


def harness(n, body, features=""):
    init = ", ".join(["esbmc::any_u8()"] * n)
    return (features + PRELUDE.replace("{n}", str(n)) + "\nfn main() {\n" +
            SETUP.format(n=n, init=init) + body + "}\n")


def crates(n):
    out = {}

    def add(name, body, features=""):
        out[f"{name}_{n}"] = harness(n, body, features)

    add("chars_next", """    let mut it = s.chars();
    match it.next() {
        Some(c) => {
            let l = c.len_utf8();
            let mut buf = [0u8; 4];
            let e = c.encode_utf8(&mut buf).as_bytes();
            assert!(l <= b.len());
            assert!(same(e, &b[..l]));
            assert!(same(it.as_str().as_bytes(), &b[l..]));
        }
        None => assert!(b.len() == 0),
    }
""")
    add("chars_next_fail", """    let mut it = s.chars();
    match it.next() {
        Some(c) => assert!(c.len_utf8() == 1),
        None => {}
    }
""")
    add("chars_next_back", """    let mut it = s.chars();
    match it.next_back() {
        Some(c) => {
            let l = c.len_utf8();
            let mut buf = [0u8; 4];
            let e = c.encode_utf8(&mut buf).as_bytes();
            assert!(l <= b.len());
            assert!(same(e, &b[b.len() - l..]));
            assert!(same(it.as_str().as_bytes(), &b[..b.len() - l]));
        }
        None => assert!(b.len() == 0),
    }
""")
    add("chars_next_back_fail", """    let mut it = s.chars();
    match it.next_back() {
        Some(c) => assert!(c.len_utf8() == 1),
        None => {}
    }
""")
    add("chars_as_str", """    let it = s.chars();
    assert!(same(it.as_str().as_bytes(), b));
""")
    add("chars_as_str_fail", """    let mut it = s.chars();
    let _ = it.next();
    assert!(same(it.as_str().as_bytes(), b));
""")
    add("chars_next_all", """    let mut it = s.chars();
    let mut used = 0;
    let mut k = 0;
    while k < N {
        match it.next() {
            Some(c) => used += c.len_utf8(),
            None => break,
        }
        k += 1;
    }
    assert!(used == b.len());
    assert!(it.as_str().len() == 0);
""")
    add("chars_next_all_fail", """    let mut it = s.chars();
    let mut used = 0;
    let mut k = 0;
    while k < N {
        match it.next() {
            Some(_) => used += 1,
            None => break,
        }
        k += 1;
    }
    assert!(used == b.len());
""")
    add("chars_nth", """    let k = esbmc::any_usize();
    esbmc::assume(k <= N);
    let mut it = s.chars();
    let mut it2 = s.chars();
    let mut j = 0;
    let mut want = None;
    while j < N {
        let c = it2.next();
        if j == k {
            want = c;
        }
        j += 1;
    }
    assert!(it.nth(k) == want);
""")
    add("chars_count", """    let mut it = s.chars();
    let mut k = 0;
    while k < N {
        if it.next().is_none() {
            break;
        }
        k += 1;
    }
    assert!(s.chars().count() == k);
""")
    add("chars_count_fail", """    assert!(s.chars().count() == b.len());
""")
    add("chars_last", """    let want = s.chars().next_back();
    assert!(s.chars().last() == want);
""")
    add("chars_rev", """    let mut f = s.chars();
    let mut r = s.chars().rev();
    let mut k = 0;
    while k < N {
        assert!(f.next_back() == r.next());
        k += 1;
    }
""")
    add("char_indices_next", """    let mut it = s.char_indices();
    match it.next() {
        Some((i, c)) => {
            assert!(i == 0);
            assert!(s.is_char_boundary(c.len_utf8()));
        }
        None => assert!(b.len() == 0),
    }
""")
    add("bytes_next", """    let mut it = s.bytes();
    let mut k = 0;
    while let Some(x) = it.next() {
        assert!(x == b[k]);
        k += 1;
    }
    assert!(k == b.len());
""")
    add("bytes_next_fail", """    let mut it = s.bytes();
    let mut k = 0;
    while let Some(_) = it.next() {
        k += 1;
    }
    assert!(k + 1 == b.len());
""")
    add("split_char_next", """    let mut it = s.split(',');
    let first = it.next();
    match first {
        Some(p) => {
            let pb = p.as_bytes();
            assert!(pb.len() <= b.len());
            assert!(same(pb, &b[..pb.len()]));
            let mut k = 0;
            while k < pb.len() {
                assert!(pb[k] != b',');
                k += 1;
            }
        }
        None => assert!(false),
    }
""")
    add("split_char_next_fail", """    let mut it = s.split(',');
    match it.next() {
        Some(p) => assert!(p.len() < b.len()),
        None => {}
    }
""")
    add("split_char_next_back", """    let mut it = s.split(',');
    match it.next_back() {
        Some(p) => {
            let pb = p.as_bytes();
            assert!(pb.len() <= b.len());
            assert!(same(pb, &b[b.len() - pb.len()..]));
            let mut k = 0;
            while k < pb.len() {
                assert!(pb[k] != b',');
                k += 1;
            }
        }
        None => assert!(false),
    }
""")
    add("split_inclusive_next", """    let mut it = s.split_inclusive(',');
    match it.next() {
        Some(p) => {
            let pb = p.as_bytes();
            assert!(pb.len() <= b.len());
            assert!(same(pb, &b[..pb.len()]));
        }
        None => assert!(b.len() == 0),
    }
""")
    add("split_inclusive_next_fail", """    let mut it = s.split_inclusive(',');
    match it.next() {
        Some(p) => assert!(p.len() < b.len()),
        None => {}
    }
""")
    add("matches_next", """    let mut it = s.matches(',');
    let mut k = 0;
    while k < N {
        match it.next() {
            Some(m) => assert!(m.as_bytes()[0] == b','),
            None => break,
        }
        k += 1;
    }
""")
    add("match_indices_next", """    let mut it = s.match_indices(',');
    match it.next() {
        Some((i, m)) => {
            assert!(i < b.len());
            assert!(b[i] == b',');
            assert!(m.len() == 1);
        }
        None => {}
    }
""")
    add("match_indices_next_back", """    let mut it = s.match_indices(',');
    match it.next_back() {
        Some((i, m)) => {
            assert!(i < b.len());
            assert!(b[i] == b',');
            assert!(m.len() == 1);
        }
        None => {}
    }
""")
    add("match_indices_next_fail", """    let mut it = s.match_indices(',');
    match it.next() {
        Some((i, _)) => assert!(i == 0),
        None => {}
    }
""")
    add("split_ascii_whitespace_next", """    let mut it = s.split_ascii_whitespace();
    match it.next() {
        Some(p) => {
            assert!(p.len() > 0);
            let mut k = 0;
            while k < p.len() {
                assert!(!p.as_bytes()[k].is_ascii_whitespace());
                k += 1;
            }
        }
        None => {}
    }
""")
    add("split_ascii_whitespace_next_fail", """    let mut it = s.split_ascii_whitespace();
    assert!(it.next().is_some());
""")
    add("lines_next", """    let mut it = s.lines();
    match it.next() {
        Some(p) => {
            assert!(p.len() <= b.len());
            let mut k = 0;
            while k < p.len() {
                assert!(p.as_bytes()[k] != b'\\n');
                k += 1;
            }
        }
        None => assert!(b.len() == 0),
    }
""")
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    count = 0
    for n in SIZES:
        for name, text in crates(n).items():
            d = root / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "main.rs").write_text(text)
            count += 1
    print(f"wrote {count} crates under {root}")


if __name__ == "__main__":
    main()
