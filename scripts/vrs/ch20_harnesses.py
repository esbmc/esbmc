#!/usr/bin/env python3
"""Write the Challenge 20 (char `str::pattern`) harness crates for the native
Rust frontend, one directory per harness, each with a main.rs.

The char searchers of `core::str::pattern` (`CharSearcher`,
`MultiCharEqSearcher` behind `[char; N]`, `&[char; N]`, `&[char]` and a
`FnMut(char) -> bool`) are private and their `Pattern` trait is unstable, so a
harness reaches them through the stable `str` methods that build a searcher
and consume it: `find`, `rfind`, `contains`, `starts_with`, `ends_with`,
`split_once`, `rsplit_once`, `strip_prefix`, `strip_suffix`,
`trim_start_matches`, `trim_end_matches`, `trim_matches`, `matches`,
`rmatches`, `match_indices` and `split`. The code under test is core's own
(no copy). The haystack is a valid UTF-8 `&str` of 0..=N bytes built by
`core::str::from_utf8` on nondeterministic bytes; a pattern is one or two
nondeterministic chars. Each harness states the method's result against a
naive reference over `char_indices` (the safety property of the challenge, that
returned indices lie on char boundaries, is part of it) and asserts
`is_char_boundary` on every index the method returns.

The bound N is a bound: Challenge 20 says "The verification must be
unbounded", so a result here is a result for haystacks of at most N bytes and
does not solve the challenge. These are not Kani's harnesses (those state a
type invariant on the private searcher state, which needs a copy of core's
code) and "expected" is the challenge text's verdict. Each directory name ends
in `_fail` when the harness must read FAILED.

usage: ch20_harnesses.py <output directory>
"""
import sys
from pathlib import Path

SIZES = [5]

# name: (pattern expression over a and b, single char pattern)
KINDS = {
    "char": "a",
    "array": "[a, b]",
    "array_ref": "&[a, b]",
    "slice": "&[a, b][..]",
    "predicate": "|c: char| c == a || c == b",
}

PRELUDE = """\
const N: usize = {n};

fn m(c: char, a: char, b: char) -> bool {
    c == a || c == b
}

fn ref_find(s: &str, a: char, b: char) -> Option<(usize, usize)> {
    for (i, c) in s.char_indices() {
        if m(c, a, b) {
            return Some((i, c.len_utf8()));
        }
    }
    None
}

fn ref_rfind(s: &str, a: char, b: char) -> Option<(usize, usize)> {
    let mut r = None;
    for (i, c) in s.char_indices() {
        if m(c, a, b) {
            r = Some((i, c.len_utf8()));
        }
    }
    r
}

// Bytes of the longest prefix whose chars all match.
fn ref_lead(s: &str, a: char, b: char) -> usize {
    for (i, c) in s.char_indices() {
        if !m(c, a, b) {
            return i;
        }
    }
    s.len()
}

// Length of `s` without its matching suffix.
fn ref_keep(s: &str, a: char, b: char) -> usize {
    let mut keep = 0;
    for (i, c) in s.char_indices() {
        if !m(c, a, b) {
            keep = i + c.len_utf8();
        }
    }
    keep
}

fn ref_count(s: &str, a: char, b: char) -> usize {
    let mut k = 0;
    for (_, c) in s.char_indices() {
        if m(c, a, b) {
            k += 1;
        }
    }
    k
}

fn main() {
    let bytes: [u8; N] = [{bytes}];
    let n = esbmc::any_usize();
    esbmc::assume(n <= N);
    let r = core::str::from_utf8(&bytes[..n]);
    esbmc::assume(r.is_ok());
    let s = r.unwrap();
    let a = esbmc::any_char();
{second}
{body}}
"""


def harness(n, kind, body):
    second = "    let b = a;" if kind == "char" else "    let b = esbmc::any_char();"
    p = KINDS[kind]
    text = PRELUDE.replace("{n}", str(n))
    text = text.replace("{bytes}", ", ".join(["esbmc::any_u8()"] * n))
    text = text.replace("{second}", second)
    text = text.replace("{body}", body.replace("PAT", p))
    return text


METHODS = {}

METHODS["find"] = """    let r = s.find(PAT);
    match ref_find(s, a, b) {
        Some((i, _)) => assert!(r == Some(i)),
        None => assert!(r.is_none()),
    }
    if let Some(i) = r {
        assert!(s.is_char_boundary(i));
    }
"""

METHODS["rfind"] = """    let r = s.rfind(PAT);
    match ref_rfind(s, a, b) {
        Some((i, _)) => assert!(r == Some(i)),
        None => assert!(r.is_none()),
    }
    if let Some(i) = r {
        assert!(s.is_char_boundary(i));
    }
"""

METHODS["contains"] = """    assert!(s.contains(PAT) == ref_find(s, a, b).is_some());
"""

METHODS["starts_with"] = """    let first = match s.chars().next() {
        Some(c) => m(c, a, b),
        None => false,
    };
    assert!(s.starts_with(PAT) == first);
"""

METHODS["ends_with"] = """    let last = match s.chars().next_back() {
        Some(c) => m(c, a, b),
        None => false,
    };
    assert!(s.ends_with(PAT) == last);
"""

METHODS["split_once"] = """    match ref_find(s, a, b) {
        Some((i, l)) => {
            let (x, y) = s.split_once(PAT).unwrap();
            assert!(x.len() == i);
            assert!(y.len() == s.len() - i - l);
        }
        None => assert!(s.split_once(PAT).is_none()),
    }
"""

METHODS["rsplit_once"] = """    match ref_rfind(s, a, b) {
        Some((i, l)) => {
            let (x, y) = s.rsplit_once(PAT).unwrap();
            assert!(x.len() == i);
            assert!(y.len() == s.len() - i - l);
        }
        None => assert!(s.rsplit_once(PAT).is_none()),
    }
"""

METHODS["strip_prefix"] = """    match s.chars().next() {
        Some(c) if m(c, a, b) => {
            let r = s.strip_prefix(PAT).unwrap();
            assert!(r.len() == s.len() - c.len_utf8());
        }
        _ => assert!(s.strip_prefix(PAT).is_none()),
    }
"""

METHODS["strip_suffix"] = """    match s.chars().next_back() {
        Some(c) if m(c, a, b) => {
            let r = s.strip_suffix(PAT).unwrap();
            assert!(r.len() == s.len() - c.len_utf8());
        }
        _ => assert!(s.strip_suffix(PAT).is_none()),
    }
"""

METHODS["trim_start_matches"] = """    let t = s.trim_start_matches(PAT);
    assert!(t.len() == s.len() - ref_lead(s, a, b));
"""

METHODS["trim_end_matches"] = """    let t = s.trim_end_matches(PAT);
    assert!(t.len() == ref_keep(s, a, b));
"""

METHODS["trim_matches"] = """    let t = s.trim_matches(PAT);
    let lead = ref_lead(s, a, b);
    let keep = ref_keep(s, a, b);
    let want = if lead == s.len() { 0 } else { keep - lead };
    assert!(t.len() == want);
"""

METHODS["matches"] = """    assert!(s.matches(PAT).count() == ref_count(s, a, b));
"""

METHODS["rmatches"] = """    assert!(s.rmatches(PAT).count() == ref_count(s, a, b));
"""

METHODS["match_indices"] = """    let mut k = 0;
    for (i, t) in s.match_indices(PAT) {
        k += 1;
        assert!(s.is_char_boundary(i));
        assert!(s.is_char_boundary(i + t.len()));
    }
    assert!(k == ref_count(s, a, b));
"""

METHODS["split"] = """    assert!(s.split(PAT).count() == ref_count(s, a, b) + 1);
"""

# Wrong specifications; each must read FAILED.
FAIL_METHODS = {
    "find_none": "    assert!(s.find(PAT).is_none());\n",
    "strip_prefix_always": "    assert!(s.strip_prefix(PAT).is_some());\n",
    "trim_start_untouched": "    assert!(s.trim_start_matches(PAT).len() == s.len());\n",
    "split_off_by_one": "    assert!(s.split(PAT).count() == ref_count(s, a, b));\n",
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    count = 0
    for n in SIZES:
        for kind in KINDS:
            for name, body in METHODS.items():
                d = root / f"{name}_{kind}_{n}"
                d.mkdir(parents=True, exist_ok=True)
                (d / "main.rs").write_text(harness(n, kind, body))
                count += 1
            for name, body in FAIL_METHODS.items():
                d = root / f"{name}_{kind}_{n}_fail"
                d.mkdir(parents=True, exist_ok=True)
                (d / "main.rs").write_text(harness(n, kind, body))
                count += 1
    print(f"wrote {count} crates under {root}")


if __name__ == "__main__":
    main()
