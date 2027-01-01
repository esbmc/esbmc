#!/usr/bin/env python3
"""Write the Challenge 21 (`&str` patterns, `StrSearcher`) harness crates for the
native Rust frontend, one directory per harness, each with a main.rs.

`StrSearcher` and its `Pattern` trait are not stable, so a harness reaches the
searcher through the stable `str` methods that build and consume it. The code
under test is core's own `next`, `next_match`, `next_reject`, `next_back`,
`next_match_back` and `next_reject_back`; `StrSearcher::new` is the body the
driver builds (COVERAGE.md, `str` searches for a `&str` pattern).

The haystack is a valid UTF-8 text of exactly N nondeterministic bytes: any
ASCII bytes, or (`_utf8`) one nondeterministic two-byte char and any ASCII
bytes in either order. The pattern is a constant. A harness compares the result
with a naive search over the bytes, which also gives that every index lies on a
char boundary, the safety property of the challenge. The frontend rejects a call
of `from_utf8_unchecked` in the crate, so a cast makes the text. The ones whose name ends
in `_fail` state a wrong property and must read FAILED.

Challenge 21 says "The verification must be unbounded", so these bounded
harnesses do not solve it. They are not Kani's.

usage: ch21_harnesses.py <output directory>
"""
import sys
from pathlib import Path

ASCII = """\
    let bytes: [u8; N] = [{any}];
    for b in bytes {{
        esbmc::assume(b < 128);
    }}
"""

# U+0080 to U+07FF are the chars of two bytes, 0xC2..=0xDF and 0x80..=0xBF.
UTF8 = """\
    let (lead, tail, ascii) = (esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8());
    esbmc::assume(lead >= 0xC2 && lead <= 0xDF && tail >= 0x80 && tail <= 0xBF);
    esbmc::assume(ascii < 128);
    let bytes: [u8; N] = if esbmc::any_bool() {{ [lead, tail, ascii] }} else {{ [ascii, lead, tail] }};
"""

PRELUDE = """\
const N: usize = {n};
const P: &str = "{pattern}";

fn at(bytes: &[u8; N], i: usize) -> bool {{
    let p = P.as_bytes();
    let mut k = 0;
    while k < p.len() {{
        if i + k >= N || bytes[i + k] != p[k] {{
            return false;
        }}
        k += 1;
    }}
    true
}}

fn first(bytes: &[u8; N]) -> Option<usize> {{
    let mut i = 0;
    while i < N {{
        if at(bytes, i) {{
            return Some(i);
        }}
        i += 1;
    }}
    None
}}

fn last(bytes: &[u8; N]) -> Option<usize> {{
    let mut i = N;
    while i > 0 {{
        i -= 1;
        if at(bytes, i) {{
            return Some(i);
        }}
    }}
    None
}}

fn count(bytes: &[u8; N]) -> usize {{
    let (mut i, mut k) = (0, 0);
    while i < N {{
        if at(bytes, i) {{
            k += 1;
            i += P.len();
        }} else {{
            i += 1;
        }}
    }}
    k
}}

fn main() {{
{text}    let s: &str = unsafe {{ &*(&bytes[..] as *const [u8] as *const str) }};
{body}}}
"""

METHODS = {
    "contains": "    assert!(s.contains(P) == first(&bytes).is_some());\n",
    "find": "    assert!(s.find(P) == first(&bytes));\n",
    "rfind": "    assert!(s.rfind(P) == last(&bytes));\n",
    "matches": "    assert!(s.matches(P).count() == count(&bytes));\n",
    "rmatches": "    assert!(s.rmatches(P).count() == count(&bytes));\n",
    "split": "    assert!(s.split(P).count() == count(&bytes) + 1);\n",
    "rsplit": "    assert!(s.rsplit(P).count() == count(&bytes) + 1);\n",
    "splitn": "    assert!(s.splitn(2, P).count() == 1 + first(&bytes).is_some() as usize);\n",
    "rsplitn": "    assert!(s.rsplitn(2, P).count() == 1 + last(&bytes).is_some() as usize);\n",
    "split_inclusive": """\
    let ends = last(&bytes) == Some(N - P.len());
    assert!(s.split_inclusive(P).count() == count(&bytes) + !ends as usize);
""",
    "match_indices": """\
    for (i, t) in s.match_indices(P) {
        assert!(at(&bytes, i) && t.len() == P.len());
        assert!(s.is_char_boundary(i) && s.is_char_boundary(i + P.len()));
    }
""",
    "rmatch_indices": """\
    for (i, t) in s.rmatch_indices(P) {
        assert!(at(&bytes, i) && t.len() == P.len());
        assert!(s.is_char_boundary(i) && s.is_char_boundary(i + P.len()));
    }
""",
    "split_once": """\
    match (s.split_once(P), first(&bytes)) {
        (Some((x, y)), Some(i)) => assert!(x.len() == i && y.len() == N - i - P.len()),
        (r, i) => assert!(r.is_none() && i.is_none()),
    }
""",
    "rsplit_once": """\
    match (s.rsplit_once(P), last(&bytes)) {
        (Some((x, y)), Some(i)) => assert!(x.len() == i && y.len() == N - i - P.len()),
        (r, i) => assert!(r.is_none() && i.is_none()),
    }
""",
    # next_reject and next_reject_back.
    "trim_start_matches": """\
    let mut i = 0;
    while i < N && at(&bytes, i) {
        i += P.len();
    }
    assert!(s.trim_start_matches(P).len() == N - i);
""",
    "trim_end_matches": """\
    let mut i = N;
    while i >= P.len() && at(&bytes, i - P.len()) {
        i -= P.len();
    }
    assert!(s.trim_end_matches(P).len() == i);
""",
}

FAIL = {
    "find": "    assert!(s.find(P) != Some(N - P.len()));\n",
    "rfind": "    assert!(s.rfind(P) != Some(0));\n",
    "split": "    assert!(s.split(P).count() == 1);\n",
    "rsplitn": "    assert!(s.rsplitn(2, P).count() == 1);\n",
    "trim_start_matches": "    assert!(s.trim_start_matches(P).len() == N);\n",
    "trim_end_matches": "    assert!(s.trim_end_matches(P).len() == N);\n",
}

# suffix: (N, pattern, text)
TEXTS = {
    "a_3": (3, "a", ASCII),
    "ab_3": (3, "ab", ASCII),
    "e_acute_3_utf8": (3, "\u00e9", UTF8),
}


def write(directory, spec, body):
    n, pattern, text = spec
    directory.mkdir(parents=True, exist_ok=True)
    source = PRELUDE.format(
        n=n,
        pattern=pattern,
        text=text.format(any=", ".join(["esbmc::any_u8()"] * n)),
        body=body)
    (directory / "main.rs").write_text(source, encoding="utf-8")


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = Path(sys.argv[1])
    for suffix, spec in TEXTS.items():
        for name, body in METHODS.items():
            write(root / f"{name}_{suffix}", spec, body)
        for name, body in FAIL.items():
            write(root / f"{name}_{suffix}_fail", spec, body)
    print(f"wrote {len(TEXTS) * (len(METHODS) + len(FAIL))} crates under {root}")


if __name__ == "__main__":
    main()
