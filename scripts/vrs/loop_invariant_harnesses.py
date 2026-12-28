#!/usr/bin/env python3
"""Write harness crates for functions of Challenge 17 (`slice`) whose loop has an
`esbmc::loop_invariant`, for the native Rust frontend, one directory per harness,
each with a main.rs. Run them with `--loop-invariant-check`.

`binary_search_by`, `partition_dedup_by` and the `revswap` of `reverse` are copies of
library/core/src/slice/mod.rs of verify-rust-std 583ec8f9c776. The edits: `self` is a
parameter, `const` and the attributes are dropped, comments are removed, and each loop
gets an invariant. A copy is not the standard library.

`binary_search` takes a slice of any length up to isize::MAX bytes and a comparator that
returns anything: the length is not bounded. The slice is not initialised and the
comparator does not read it. `dedup` and `revswap` use arrays of 4 and 8 elements, and
ESBMC only checks their invariants on entry and unwinds the loops, as it cannot tell what
they write through a callee: they are bounded. A directory name ending in `_fail` states a wrong property or
breaks an index and must read FAILED.

usage: loop_invariant_harnesses.py <output directory>
"""
import sys
from pathlib import Path

SEARCH = """use std::alloc::{alloc, Layout};
use std::cmp::Ordering::{self, *};
use std::hint;

fn binary_search_by<'a, T, F>(this: &'a [T], mut f: F) -> Result<usize, usize>
where
    F: FnMut(&'a T) -> Ordering,
{
    let mut size = this.len();
    if size == 0 {
        return Err(0);
    }
    let mut base = 0usize;
    esbmc::loop_invariant(|| size >= 1 && size <= this.len() && base <= this.len() - size);
    while size > 1 {
        let half = size / 2;
        let mid = base + half;
        let cmp = f(unsafe { this.get_unchecked(mid) });
        base = hint::select_unpredictable(cmp == Greater, base, mid);
        size -= half;
    }
    let cmp = f(unsafe { this.get_unchecked(base) });
    if cmp == Equal {
        unsafe { hint::assert_unchecked(base < this.len()) };
        Ok(base)
    } else {
        let result = base + (cmp == Less) as usize;
        unsafe { hint::assert_unchecked(result <= this.len()) };
        Err(result)
    }
}

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n > 0 && n <= isize::MAX as usize / size_of::<TYPE>());
    let v = unsafe {
        let layout = Layout::from_size_align_unchecked(n * size_of::<TYPE>(), align_of::<TYPE>());
        std::slice::from_raw_parts(alloc(layout) as *const TYPE, n)
    };
    let order = |_: &TYPE| match esbmc::any_u8() {
        0 => Less,
        1 => Equal,
        _ => Greater,
    };
    match binary_search_by(v, order) {
        Ok(i) => assert!(i < n),
        Err(i) => assert!(i <= n),
    }
}
"""
DEDUP = """use std::mem;

fn partition_dedup_by<T, F>(this: &mut [T], mut same_bucket: F) -> (&mut [T], &mut [T])
where
    F: FnMut(&mut T, &mut T) -> bool,
{
    let len = this.len();
    if len <= 1 {
        return (this, &mut []);
    }
    let ptr = this.as_mut_ptr();
    let mut next_read: usize = 1;
    let mut next_write: usize = 1;
    unsafe {
        esbmc::loop_invariant(|| 1 <= next_write && next_write <= next_read && next_read <= len);
        while next_read < len {
            let ptr_read = ptr.add(next_read);
            let prev_ptr_write = ptr.add(next_write - 1);
            if !same_bucket(&mut *ptr_read, &mut *prev_ptr_write) {
                if next_read != next_write {
                    let ptr_write = prev_ptr_write.add(1);
                    mem::swap(&mut *ptr_read, &mut *ptr_write);
                }
                next_write += 1;
            }
            next_read += 1;
        }
    }
    this.split_at_mut(next_write)
}

fn main() {
    let mut a = [esbmc::any_TYPE(), esbmc::any_TYPE(), esbmc::any_TYPE(), esbmc::any_TYPE()];
    let (x, y) = partition_dedup_by(&mut a, |_, _| esbmc::any_bool());
    assert!(x.len() + y.len() == 4 && x.len() >= 1);
}
"""
REVSWAP = """use std::mem;

fn revswap<T>(a: &mut [T], b: &mut [T], n: usize) {
    debug_assert!(a.len() == n);
    debug_assert!(b.len() == n);
    let (a, _) = a.split_at_mut(n);
    let (b, _) = b.split_at_mut(n);
    let mut i = 0;
    esbmc::loop_invariant(|| i <= n);
    while i < n {
        mem::swap(&mut a[i], &mut b[n - 1 - i]);
        i += 1;
    }
}

fn main() {
    let mut a = [esbmc::any_TYPE(); 8];
    let (x, y) = a.split_at_mut(4);
    revswap(x, y, 4);
}
"""
FAMILIES = {
    "binary_search": (SEARCH, "Err(i) => assert!(i <= n)", "Err(i) => assert!(i < n)"),
    "binary_search_index": (SEARCH, "let mid = base + half;", "let mid = base + half + 1;"),
    "dedup": (DEDUP, "x.len() >= 1", "x.len() == 4"),
    "revswap": (REVSWAP, "while i < n {", "while i <= n {"),
}

if len(sys.argv) != 2:
    sys.exit(__doc__)
COUNT = 0
for family, (source, good, bad) in FAMILIES.items():
    assert source.count(good) == 1
    for ty in ("u8", "u32", "u64"):
        crates = {f"{family}_{ty}_fail": source.replace(good, bad)}
        if family != "binary_search_index":
            crates[f"{family}_{ty}"] = source
        for crate, text in crates.items():
            directory = Path(sys.argv[1]) / crate
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "main.rs").write_text(text.replace("TYPE", ty), encoding="utf-8")
            COUNT += 1
print(f"{COUNT} crates")
