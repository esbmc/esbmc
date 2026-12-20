#!/usr/bin/env python3
"""Write the Challenge 8 (SmallSort) harness crates for the native Rust
frontend, one directory per harness, each with a main.rs.

The functions of the challenge live in `library/core/src/slice/sort/shared/
smallsort.rs` and are `pub(crate)` or private, so a crate cannot call them in
core. Each crate carries verbatim copies of `swap_if_less`, `insert_tail`,
`insertion_sort_shift_left`, `sort4_stable`, `CopyOnDrop` and
`has_efficient_in_place_swap`, cut from the file at the pinned verify-rust-std
commit, with these edits only:
  * `pub(crate)` and `pub` become `pub`; `const fn` is kept;
  * `intrinsics::abort_immediate()` becomes `panic!("abort")`;
  * `hint::select_unpredictable` stays a path into core;
  * the module's `use` line is replaced by the one below.
A copy is not the standard library.

A harness sorts an array of N nondeterministic elements (N in 4 and 8) of one
element type (`u8`, `u32`) through a slice of nondeterministic length 0..=N.
`is_less` is `<` or, for the stability harness, a comparison of the high
nibble. The challenge asks for unbounded proofs for arbitrary `T` and slice
length; these are bounded and monomorphic. A `_fail` crate violates the
documented safety condition (or states a wrong property).

usage: ch8_harnesses.py <smallsort.rs> <output directory>
"""
import re
import sys
from pathlib import Path

SIZES = [4, 8]
TYPES = ["u8", "u32"]

USES = ("use core::mem::{self, ManuallyDrop};\n"
        "use core::{hint, ptr};\n")


def cut(src, header):
    """The item whose first line starts with `header`, up to its closing
    brace at column 0, with the doc comment lines above it."""
    lines = src.split("\n")
    start = next(i for i, l in enumerate(lines) if l.startswith(header))
    end = next(i for i in range(start, len(lines)) if lines[i] == "}")
    first = start
    while first > 0 and lines[first - 1].startswith("///"):
        first -= 1
    return "\n".join(lines[first:end + 1])


def library(src):
    parts = [
        cut(src, "struct CopyOnDrop<T>"),
        cut(src, "impl<T> Drop for CopyOnDrop<T>"),
        cut(src, "unsafe fn swap_if_less<T, F>"),
        cut(src, "unsafe fn insert_tail<T, F"),
        cut(src, "pub fn insertion_sort_shift_left<T, F"),
        cut(src, "pub unsafe fn sort4_stable<T, F"),
        cut(src, "pub(crate) const fn has_efficient_in_place_swap<T>"),
    ]
    text = "\n\n".join(parts)
    text = text.replace("pub(crate) const fn", "pub const fn")
    text = text.replace("unsafe fn swap_if_less", "pub unsafe fn swap_if_less")
    text = text.replace("unsafe fn insert_tail", "pub unsafe fn insert_tail")
    text = text.replace("pub pub", "pub")
    text = text.replace("intrinsics::abort_immediate()", 'panic!("abort")')
    text = text.replace("size_of::<T>()", "mem::size_of::<T>()")
    return text


COUNT = """
fn count<T: PartialEq + Copy>(s: &[T; {n}], len: usize, x: T) -> usize {
    let mut c = 0;
    let mut i = 0;
    while i < {n} {
        if i < len && s[i] == x {
            c += 1;
        }
        i += 1;
    }
    c
}
"""


def crate(lib, n, t, body, extra=""):
    return (f"{USES}\n{lib}\n{COUNT.replace('{n}', str(n))}\n{extra}\n"
            f"fn main() {{\n{body}}}\n")


def arr(n, t):
    return ", ".join([f"esbmc::any_{t}()"] * n)


def crates(lib, n, t):
    out = {}
    a = arr(n, t)

    def add(name, body, extra=""):
        out[f"{name}_{t}_{n}"] = crate(lib, n, t, body, extra)

    sorted_perm = f"""
    let mut v: [{t}; {n}] = [{a}];
    let orig = v;
    let len = esbmc::any_usize();
    esbmc::assume(len <= {n});
    let offset = esbmc::any_usize();
    esbmc::assume(offset >= 1 && offset <= len);
    let mut i = 1;
    while i < {n} {{
        if i < offset {{
            esbmc::assume(v[i - 1] <= v[i]);
        }}
        i += 1;
    }}
    let orig = v;
    insertion_sort_shift_left(&mut v[..len], offset, &mut |a: &{t}, b: &{t}| a < b);
    let mut i = 1;
    while i < {n} {{
        if i < len {{
            assert!(v[i - 1] <= v[i]);
        }}
        i += 1;
    }}
    let mut i = 0;
    while i < {n} {{
        if i < len {{
            assert!(count(&v, len, orig[i]) == count(&orig, len, orig[i]));
        }}
        i += 1;
    }}
"""
    add("insertion_sort_shift_left", sorted_perm)
    add("insertion_sort_shift_left_offset0_fail", f"""
    let mut v: [{t}; {n}] = [{a}];
    let len = esbmc::any_usize();
    esbmc::assume(len <= {n});
    insertion_sort_shift_left(&mut v[..len], 0, &mut |a: &{t}, b: &{t}| a < b);
""")
    add("insertion_sort_shift_left_offset_gt_len_fail", f"""
    let mut v: [{t}; {n}] = [{a}];
    let len = esbmc::any_usize();
    esbmc::assume(len < {n});
    insertion_sort_shift_left(&mut v[..len], len + 1, &mut |a: &{t}, b: &{t}| a < b);
""")

    add("swap_if_less", f"""
    let mut v: [{t}; {n}] = [{a}];
    let x = esbmc::any_usize();
    let y = esbmc::any_usize();
    esbmc::assume(x < {n} && y < {n});
    let (vx, vy) = (v[x], v[y]);
    unsafe {{
        swap_if_less(v.as_mut_ptr(), x, y, &mut |a: &{t}, b: &{t}| a < b);
    }}
    if vy < vx {{
        assert!(v[x] == vy && v[y] == vx);
    }} else {{
        assert!(v[x] == vx && v[y] == vy);
    }}
""")
    add("swap_if_less_oob_fail", f"""
    let mut v: [{t}; {n}] = [{a}];
    let x = esbmc::any_usize();
    let y = esbmc::any_usize();
    esbmc::assume(x < {n} && y <= {n} + 1 && y >= {n});
    unsafe {{
        swap_if_less(v.as_mut_ptr(), x, y, &mut |a: &{t}, b: &{t}| a < b);
    }}
""")

    if n >= 4:
        add("sort4_stable", f"""
    let src: [{t}; 4] = [esbmc::any_{t}(), esbmc::any_{t}(), esbmc::any_{t}(), esbmc::any_{t}()];
    let mut dst = [0 as {t}; 4];
    unsafe {{
        sort4_stable(src.as_ptr(), dst.as_mut_ptr(), &mut |a: &{t}, b: &{t}| a < b);
    }}
    assert!(dst[0] <= dst[1] && dst[1] <= dst[2] && dst[2] <= dst[3]);
    let mut i = 0;
    while i < 4 {{
        let mut cs = 0;
        let mut cd = 0;
        let mut j = 0;
        while j < 4 {{
            if src[j] == src[i] {{ cs += 1; }}
            if dst[j] == src[i] {{ cd += 1; }}
            j += 1;
        }}
        assert!(cs == cd);
        i += 1;
    }}
""")
        add("sort4_stable_keys", f"""
    // The low nibble tags the input position, so equal keys are distinguishable.
    let src: [{t}; 4] = [
        (esbmc::any_{t}() & !15) | 0,
        (esbmc::any_{t}() & !15) | 1,
        (esbmc::any_{t}() & !15) | 2,
        (esbmc::any_{t}() & !15) | 3,
    ];
    let mut dst = [0 as {t}; 4];
    unsafe {{
        sort4_stable(src.as_ptr(), dst.as_mut_ptr(), &mut |a: &{t}, b: &{t}| (*a >> 4) < (*b >> 4));
    }}
    let mut i = 0;
    while i < 3 {{
        assert!((dst[i] >> 4) <= (dst[i + 1] >> 4));
        if (dst[i] >> 4) == (dst[i + 1] >> 4) {{
            assert!((dst[i] & 15) < (dst[i + 1] & 15));
        }}
        i += 1;
    }}
    let mut seen = 0u32;
    let mut i = 0;
    while i < 4 {{
        seen |= 1 << (dst[i] & 15);
        i += 1;
    }}
    assert!(seen == 15);
""")
        add("sort4_stable_short_dst_fail", f"""
    let src: [{t}; 4] = [esbmc::any_{t}(), esbmc::any_{t}(), esbmc::any_{t}(), esbmc::any_{t}()];
    let mut dst = [0 as {t}; 3];
    unsafe {{
        sort4_stable(src.as_ptr(), dst.as_mut_ptr(), &mut |a: &{t}, b: &{t}| a < b);
    }}
""")
        add("sort4_stable_wrong_order_fail", f"""
    let src: [{t}; 4] = [esbmc::any_{t}(), esbmc::any_{t}(), esbmc::any_{t}(), esbmc::any_{t}()];
    let mut dst = [0 as {t}; 4];
    unsafe {{
        sort4_stable(src.as_ptr(), dst.as_mut_ptr(), &mut |a: &{t}, b: &{t}| a < b);
    }}
    assert!(dst[0] >= dst[1]);
""")
    return out


def main():
    src = Path(sys.argv[1]).read_text()
    out = Path(sys.argv[2])
    lib = library(src)
    for t in TYPES:
        for n in SIZES:
            for name, text in crates(lib, n, t).items():
                d = out / name
                d.mkdir(parents=True, exist_ok=True)
                (d / "main.rs").write_text(text)
    d = out / "has_efficient_in_place_swap"
    d.mkdir(parents=True, exist_ok=True)
    (d / "main.rs").write_text(USES + "\n" + lib + """

fn main() {
    assert!(has_efficient_in_place_swap::<u8>());
    assert!(has_efficient_in_place_swap::<u32>());
    assert!(has_efficient_in_place_swap::<u64>());
    assert!(has_efficient_in_place_swap::<()>());
    assert!(!has_efficient_in_place_swap::<[u8; 9]>());
    assert!(!has_efficient_in_place_swap::<(u64, u64)>());
}
""")


if __name__ == "__main__":
    main()
