#!/usr/bin/env python3
"""Write harness crates of Challenges 17 (`slice`), 23 and 24 (`Vec`) and 25
(`VecDeque`) whose slices have any length, for the native Rust frontend, one
directory per harness, each with a main.rs.

The length is nondeterministic, from 1 to a quarter of the largest one that fits
in an allocation, so that a growth never overflows. The `Vec` holds zeros and one
nondeterministic value at a nondeterministic index, and the assertions are on a
nondeterministic index, so a harness has no loop and no bound of its own. They
call the public functions of alloc and core; no code is copied. A directory name
that ends in `_fail` states a wrong property and must read FAILED.

usage: any_length_vec_harnesses.py <output directory>
"""
import sys
from pathlib import Path

CRATE = """fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n >= 1 && n <= isize::MAX as usize / (4 * size_of::<TYPE>()));
    let (i, j) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(i < n && j < n);
    let x = esbmc::any_TYPE();
    let mut v = vec![0TYPE; n];
    v[j] = x;
    let old = if i == j { x } else { 0 };
    CALL
    assert!(CONDITION);
}
"""

# `k` is any split point, `c` any index, `y` another value.
K = "let k = esbmc::any_usize();\n    esbmc::assume(k <= n);\n    "
C = "let c = esbmc::any_usize();\n    esbmc::assume(c < n);\n    "
Y = "let y = esbmc::any_TYPE();\n    "
DEQUE = "let mut d = std::collections::VecDeque::from(v);\n    "
TWO = "let mut w = vec![7TYPE; 2];\n    "
NEXT = "let l = it.len();"

# name: (call, property, wrong property)
HARNESSES = {
    # Challenge 23 and 24
    "index": ("", "v.len() == n && v[i] == old", "v[i] != old"),
    "from_raw_parts": (
        "let (p, l, c) = (v.as_mut_ptr(), v.len(), v.capacity());\n    std::mem::forget(v);\n"
        "    let w = unsafe { Vec::from_raw_parts(p, l, c) };",
        "w.len() == n && w[i] == old",
        "w[i] != old",
    ),
    "into_boxed_slice":
    ("let b = v.into_boxed_slice();", "b.len() == n && b[i] == old", "b[i] != old"),
    "leak": ("let b = v.leak();", "b.len() == n && b[i] == old", "b[i] != old"),
    "truncate": (K + "v.truncate(k);", "v.len() == k && (i >= k || v[i] == old)", "v.len() == n"),
    "set_len":
    (K + "unsafe { v.set_len(k) };", "v.len() == k && (i >= k || v[i] == old)", "v.len() == n"),
    "clear": ("v.clear();", "v.len() == 0 && v.capacity() >= n", "v.len() == n"),
    "pop": (
        "let r = v.pop();",
        "v.len() == n - 1 && if i == n - 1 { r == Some(old) } else { v[i] == old }",
        "r == Some(0)",
    ),
    "push": (Y + "v.push(y);", "v.len() == n + 1 && v[n] == y && v[i] == old", "v[i] == y"),
    "swap_remove": (
        C + "let r = v.swap_remove(c);",
        "v.len() == n - 1 && (i != c || r == old) && (i == c || i == n - 1 || v[i] == old)",
        "r == old",
    ),
    "insert": (
        K + Y + "v.insert(k, y);",
        "v.len() == n + 1 && v[k] == y && v[if i < k { i } else { i + 1 }] == old",
        "v[i] == old",
    ),
    "remove": (
        C + "let r = v.remove(c);",
        "v.len() == n - 1\n        && if i == c { r == old } else { v[if i < c { i } else { i - 1 }] == old }",
        "r == old",
    ),
    "split_off": (
        K + "let w = v.split_off(k);",
        "v.len() == k && w.len() == n - k && (if i < k { v[i] } else { w[i - k] }) == old",
        "v.len() == w.len()",
    ),
    "append": (
        TWO + "w.append(&mut v);",
        "w.len() == n + 2 && v.is_empty() && w[0] == 7 && w[i + 2] == old",
        "w[i] == old",
    ),
    "extend_from_slice": (
        TWO + "w.extend_from_slice(&v);",
        "w.len() == n + 2 && w[1] == 7 && w[i + 2] == old",
        "w[i] == old",
    ),
    "extend_from_within": (
        K + "v.extend_from_within(k..);",
        "v.len() == 2 * n - k && v[i] == old && (i < k || v[n + i - k] == old)",
        "v.len() == n",
    ),
    "drain": (
        K + "v.drain(..k);",
        "v.len() == n - k && (i < k || v[i - k] == old)",
        "v.len() == n",
    ),
    "drain_middle": (
        K + "let m = esbmc::any_usize();\n    esbmc::assume(m <= k);\n    v.drain(m..k);",
        "v.len() == n - (k - m) && (i >= m || v[i] == old) && (i < k || v[i - (k - m)] == old)",
        "v.len() == n",
    ),
    "spare_capacity_mut": (
        "v.reserve(4);\n    let c = v.capacity();\n    let l = v.spare_capacity_mut().len();",
        "l == c - n && v[i] == old",
        "l == 4",
    ),
    "reserve": ("v.reserve(4);", "v.capacity() >= n + 4 && v[i] == old", "v.capacity() == n"),
    "reserve_exact":
    ("v.reserve_exact(4);", "v.capacity() >= n + 4 && v[i] == old", "v.capacity() == n"),
    "shrink_to_fit": (
        "v.reserve(8);\n    v.shrink_to_fit();",
        "v.capacity() >= n && v[i] == old",
        "v[i] != old",
    ),
    "deref_mut": ("v.as_mut_slice()[i] = 9;", "v.len() == n && v[i] == 9", "v[j] == x"),
    "clone": ("let w = v.clone();", "w.len() == n && w[i] == old", "w[i] != old"),
    "resize_shorter":
    (K + "v.resize(k, 0);", "v.len() == k && (i >= k || v[i] == old)", "v.len() == n"),
    "into_iter_next": (
        "let mut it = v.into_iter();\n    let r = it.next();\n    " + NEXT,
        "l == n - 1 && (i != 0 || r == Some(old))",
        "r == Some(0)",
    ),
    "into_iter_next_back": (
        "let mut it = v.into_iter();\n    let r = it.next_back();\n    " + NEXT,
        "l == n - 1 && (i != n - 1 || r == Some(old))",
        "r == Some(0)",
    ),
    "into_iter_nth": (
        C + "let mut it = v.into_iter();\n    let r = it.nth(c);\n    " + NEXT,
        "l == n - 1 - c && (i != c || r == Some(old))",
        "r == Some(0)",
    ),
    "into_iter_collect": (
        "let w: Vec<TYPE> = v.into_iter().collect();",
        "w.len() == n && w[i] == old",
        "w[i] != old",
    ),
    # Challenge 17
    "slice_first_last": (
        "",
        "(i != 0 || v.first() == Some(&old)) && (i != n - 1 || v.last() == Some(&old))",
        "v.last() == Some(&0)",
    ),
    "slice_swap": (
        C + "let z = v[c];\n    v.swap(i, c);",
        "v[c] == old && v[i] == z",
        "v[i] == old",
    ),
    "slice_split_at": (
        K + "let (a, b) = v.split_at(k);",
        "a.len() == k && b.len() == n - k && (if i < k { a[i] } else { b[i - k] }) == old",
        "a.len() == b.len()",
    ),
    "slice_copy_from_slice": (
        "let mut w = vec![0TYPE; n];\n    w.copy_from_slice(&v);",
        "w[i] == old",
        "w[i] != old",
    ),
    "slice_copy_within": (K + "v.copy_within(k.., 0);", "i < k || v[i - k] == old", "v[i] == old"),
    # Challenge 25
    "deque_from": (DEQUE.replace("mut ", ""), "d.len() == n && d[i] == old", "d[i] != old"),
    "deque_rotate_left": (
        C + DEQUE + "d.rotate_left(c);",
        "d.len() == n && d[if i >= c { i - c } else { n - c + i }] == old",
        "d[i] == old",
    ),
    "deque_pop_front": (
        DEQUE + "let r = d.pop_front();",
        "d.len() == n - 1 && if i == 0 { r == Some(old) } else { d[i - 1] == old }",
        "r == Some(0)",
    ),
    "deque_push_front": (
        Y + DEQUE + "d.push_front(y);",
        "d.len() == n + 1 && d[0] == y && d[i + 1] == old",
        "d[i] == old",
    ),
    "deque_push_back": (
        Y + DEQUE + "d.push_back(y);",
        "d.len() == n + 1 && d[n] == y && d[i] == old",
        "d[n] == 0",
    ),
    "deque_insert": (
        K + Y + DEQUE + "d.insert(k, y);",
        "d.len() == n + 1 && d[k] == y && d[if i < k { i } else { i + 1 }] == old",
        "d[i] == old",
    ),
    "deque_remove": (
        C + DEQUE + "let r = d.remove(c);",
        "d.len() == n - 1\n        && if i == c { r == Some(old) }"
        " else { d[if i < c { i } else { i - 1 }] == old }",
        "r == Some(old)",
    ),
    "deque_split_off": (
        K + DEQUE + "let e = d.split_off(k);",
        "d.len() == k && e.len() == n - k && (if i < k { d[i] } else { e[i - k] }) == old",
        "d.len() == e.len()",
    ),
    "deque_append": (
        DEQUE + "let mut e = std::collections::VecDeque::from(vec![7TYPE; 2]);\n"
        "    e.append(&mut d);",
        "e.len() == n + 2 && e[0] == 7 && e[i + 2] == old",
        "e[i] == old",
    ),
    "deque_truncate": (
        K + DEQUE + "d.truncate(k);",
        "d.len() == k && (i >= k || d[i] == old)",
        "d.len() == n",
    ),
    "deque_make_contiguous": (
        C + DEQUE + "d.rotate_left(c);\n    let l = d.make_contiguous().len();",
        "l == n && d[if i >= c { i - c } else { n - c + i }] == old",
        "d[i] == old",
    ),
}


def crates():
    for name, (call, good, wrong) in HARNESSES.items():
        for rust_type in ("u8", "u32"):
            for suffix, condition in (("", good), ("_fail", wrong)):
                source = CRATE.replace("CALL", call).replace("CONDITION", condition)
                yield f"{name}_{rust_type}{suffix}", source.replace("TYPE", rust_type)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    for name, source in crates():
        crate = Path(sys.argv[1]) / name
        crate.mkdir(parents=True, exist_ok=True)
        (crate / "main.rs").write_text(source)


if __name__ == "__main__":
    main()
