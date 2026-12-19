#!/usr/bin/env python3
"""Write the Challenge 13 (`CStr`) harness crates for the native Rust frontend,
one directory per harness, each with a main.rs.

A harness builds a nondeterministic byte array of N elements (N in 4 and 8) and
a slice of nondeterministic length 0..=N, calls the public `core::ffi::CStr`
method on it and asserts the specification in safe Rust: the safety invariant
of `CStr` is "the last byte is the only nul" (`valid` below), the same
statement `CStr::is_safe` makes in the challenge's Kani harnesses. The bound N
is a bound: the challenge allows bounded harnesses ("Harnesses may be
bounded"), and a result here is a result for slices of at most N bytes.

Methods: `from_bytes_with_nul`, `from_bytes_until_nul`, `count_bytes`,
`is_empty`, `to_bytes`, `to_bytes_with_nul`, `bytes`, `to_str`, `as_ptr`,
`Index<RangeFrom<usize>>`. The unsafe functions of the criteria
(`from_ptr`, `from_bytes_with_nul_unchecked`) are written too, to record the
construct the frontend stops at. No code is copied from core. These are not
Kani's contracts and the set is not Kani's: "expected" is the challenge
text's verdict. Each directory name ends in `_fail` when the harness must read
FAILED.

usage: ch13_harnesses.py <output directory>
"""
import sys
from pathlib import Path

SIZES = [4, 8]

PRELUDE = """\
use std::ffi::CStr;

const N: usize = {n};

// Loops run to the constant N and test `i < len` inside: a loop bounded by a
// symbolic length does not terminate under symbolic execution.
fn valid(b: &[u8]) -> bool {
    let mut i = 0;
    while i < N {
        if i + 1 < b.len() && b[i] == 0 {
            return false;
        }
        i += 1;
    }
    b.len() >= 1 && b[b.len() - 1] == 0
}

fn first_nul(b: &[u8]) -> Option<usize> {
    let mut i = 0;
    while i < N {
        if i < b.len() && b[i] == 0 {
            return Some(i);
        }
        i += 1;
    }
    None
}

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


def array(n):
    return "[" + ", ".join(["esbmc::any_u8()"] * n) + "]"


def slice_setup(n):
    return f"""    let a: [u8; {n}] = {array(n)};
    let n = esbmc::any_usize();
    esbmc::assume(n <= {n});
    let s = &a[..n];
"""


def harness(name, n, body, features=""):
    return f"{features}{PRELUDE.replace('{n}', str(n))}\nfn main() {{\n{slice_setup(n)}{body}}}\n"


def crates(n):
    out = {}
    out[f"from_bytes_with_nul_{n}"] = harness(
        "with_nul", n, """    match CStr::from_bytes_with_nul(s) {
        Ok(c) => {
            assert!(valid(s));
            assert!(same(c.to_bytes_with_nul(), s));
            assert!(c.count_bytes() + 1 == s.len());
        }
        Err(_) => assert!(!valid(s)),
    }
""")
    out[f"from_bytes_with_nul_fail_{n}"] = harness(
        "with_nul", n, """    assert!(CStr::from_bytes_with_nul(s).is_ok());
""")
    out[f"from_bytes_until_nul_{n}"] = harness(
        "until_nul", n, """    match CStr::from_bytes_until_nul(s) {
        Ok(c) => {
            let p = first_nul(s).unwrap();
            assert!(same(c.to_bytes_with_nul(), &s[..p + 1]));
            assert!(same(c.to_bytes(), &s[..p]));
            assert!(valid(c.to_bytes_with_nul()));
        }
        Err(_) => assert!(first_nul(s).is_none()),
    }
""")
    out[f"from_bytes_until_nul_fail_{n}"] = harness(
        "until_nul", n, """    assert!(CStr::from_bytes_until_nul(s).is_ok());
""")
    pre = """    esbmc::assume(valid(s));
    let c = CStr::from_bytes_with_nul(s).unwrap();
"""
    out[f"count_bytes_{n}"] = harness("count", n, pre + """    assert!(c.count_bytes() == s.len() - 1);
    assert!(c.count_bytes() == c.to_bytes().len());
""")
    out[f"count_bytes_fail_{n}"] = harness("count", n, pre + """    assert!(c.count_bytes() == s.len());
""")
    out[f"is_empty_{n}"] = harness("empty", n, pre + """    assert!(c.is_empty() == (s.len() == 1));
    assert!(c.is_empty() == (c.to_bytes().len() == 0));
""")
    out[f"is_empty_fail_{n}"] = harness("empty", n, pre + """    assert!(!c.is_empty());
""")
    out[f"to_bytes_{n}"] = harness("to_bytes", n, pre + """    let b = c.to_bytes();
    assert!(b.len() + 1 == s.len());
    assert!(same(b, &s[..s.len() - 1]));
    assert!(first_nul(b).is_none());
""")
    out[f"to_bytes_fail_{n}"] = harness("to_bytes", n, pre + """    assert!(same(c.to_bytes(), s));
""")
    out[f"to_bytes_with_nul_{n}"] = harness("to_bytes_with_nul", n, pre + """    let b = c.to_bytes_with_nul();
    assert!(same(b, s));
    assert!(valid(b));
""")
    out[f"to_bytes_with_nul_fail_{n}"] = harness("to_bytes_with_nul", n, pre + """    assert!(c.to_bytes_with_nul().len() == s.len() - 1);
""")
    out[f"bytes_{n}"] = harness("bytes", n, pre + """    let mut it = c.bytes();
    let mut k = 0;
    while let Some(x) = it.next() {
        assert!(x == s[k]);
        k += 1;
    }
    assert!(k == c.count_bytes());
""", features="#![feature(cstr_bytes)]\n")
    out[f"bytes_fail_{n}"] = harness("bytes", n, pre + """    let mut it = c.bytes();
    let mut k = 0;
    while let Some(x) = it.next() {
        assert!(x == s[k]);
        k += 1;
    }
    assert!(k == s.len());
""", features="#![feature(cstr_bytes)]\n")
    out[f"to_str_{n}"] = harness("to_str", n, pre + """    match c.to_str() {
        Ok(t) => assert!(same(t.as_bytes(), c.to_bytes())),
        Err(_) => assert!(std::str::from_utf8(c.to_bytes()).is_err()),
    }
""")
    out[f"to_str_fail_{n}"] = harness("to_str", n, pre + """    assert!(c.to_str().is_ok());
""")
    out[f"as_ptr_{n}"] = harness("as_ptr", n, pre + """    let p = c.as_ptr();
    assert!(!p.is_null());
    assert!(unsafe { *p } as u8 == s[0]);
    assert!(unsafe { *p.add(s.len() - 1) } == 0);
""")
    out[f"as_ptr_fail_{n}"] = harness("as_ptr", n, pre + """    let p = c.as_ptr();
    assert!(unsafe { *p.add(s.len()) } == 0);
""")
    out[f"index_range_from_{n}"] = harness("index", n, pre + """    let i = esbmc::any_usize();
    esbmc::assume(i <= c.count_bytes());
    let d = &c[i..];
    assert!(same(d.to_bytes_with_nul(), &s[i..]));
    assert!(d.count_bytes() == c.count_bytes() - i);
""")
    out[f"index_range_from_fail_{n}"] = harness("index", n, pre + """    let i = esbmc::any_usize();
    let _ = &c[i..];
""")
    out[f"invariant_{n}"] = harness("invariant", n, """    assert!(CStr::from_bytes_with_nul(s).is_ok() == valid(s));
    assert!(CStr::from_bytes_until_nul(s).is_ok() == first_nul(s).is_some());
""")
    out[f"from_ptr_{n}"] = harness("from_ptr", n, """    esbmc::assume(valid(s));
    let c = unsafe { CStr::from_ptr(s.as_ptr() as *const std::ffi::c_char) };
    assert!(same(c.to_bytes_with_nul(), s));
""")
    out[f"from_bytes_with_nul_unchecked_{n}"] = harness("unchecked", n, """    esbmc::assume(valid(s));
    let c = unsafe { CStr::from_bytes_with_nul_unchecked(s) };
    assert!(same(c.to_bytes_with_nul(), s));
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
