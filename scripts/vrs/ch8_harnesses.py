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
  * `intrinsics::assume(c)` becomes `hint::assert_unchecked(c)`, the stable
    form with the same safety condition;
  * `hint::select_unpredictable` stays a path into core;
  * `FreezeMarker` (core's private auto trait for `Freeze` types) is a local
    trait implemented for every type, so the `T: FreezeMarker` bounds hold for
    the integer types used here;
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

USES = ("use core::mem::{self, ManuallyDrop, MaybeUninit};\n"
        "use core::{hint, ptr, slice};\n"
        "pub trait FreezeMarker {}\n"
        "impl<T> FreezeMarker for T {}\n"
        "const SMALL_SORT_GENERAL_THRESHOLD: usize = 32;\n"
        "pub const SMALL_SORT_GENERAL_SCRATCH_LEN: usize = SMALL_SORT_GENERAL_THRESHOLD + 16;\n"
        "const SMALL_SORT_NETWORK_THRESHOLD: usize = 32;\n"
        "const SMALL_SORT_NETWORK_SCRATCH_LEN: usize = SMALL_SORT_NETWORK_THRESHOLD;\n")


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
        cut(src, "fn sort9_optimal<T, F>"),
        cut(src, "unsafe fn sort8_stable<T: FreezeMarker"),
        cut(src, "unsafe fn merge_up<T, F"),
        cut(src, "unsafe fn merge_down<T, F"),
        cut(src, "unsafe fn bidirectional_merge<T: FreezeMarker"),
        cut(src, "fn panic_on_ord_violation()"),
        cut(src, "fn sort13_optimal<T, F>"),
        cut(src, "fn small_sort_general_with_scratch<T: FreezeMarker"),
        cut(src, "fn small_sort_network<T, F>"),
    ]
    text = "\n\n".join(parts)
    text = text.replace("pub(crate) const fn", "pub const fn")
    text = text.replace("unsafe fn swap_if_less", "pub unsafe fn swap_if_less")
    text = text.replace("unsafe fn insert_tail", "pub unsafe fn insert_tail")
    text = re.sub(r"^(unsafe fn|fn) ", r"pub \1 ", text, flags=re.M)
    text = text.replace("pub pub", "pub")
    text = text.replace("intrinsics::abort_immediate()", 'panic!("abort")')
    text = text.replace("intrinsics::assume(", "hint::assert_unchecked(")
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


def crate(lib, n, body, extra=""):
    return (f"{USES}\n{lib}\n{COUNT.replace('{n}', str(n))}\n{extra}\n"
            f"fn main() {{\n{body}}}\n")


def arr(n, t):
    return ", ".join([f"esbmc::any_{t}()"] * n)


def crates(lib, n, t):
    out = {}
    a = arr(n, t)

    def add(name, body, extra=""):
        out[f"{name}_{t}_{n}"] = crate(lib, n, body, extra)

    # The low nibble tags the input position (elements with equal keys stay
    # distinguishable, and a permutation is a bit set): the result must be
    # ordered by key, stable, and contain every tag once.
    elems = ", ".join(f"(esbmc::any_{t}() & !15) | {i}" for i in range(n))
    sorted_perm = f"""
    let mut v: [{t}; {n}] = [{elems}];
    let len = esbmc::any_usize();
    esbmc::assume(len <= {n});
    let offset = esbmc::any_usize();
    esbmc::assume(offset >= 1 && offset <= len);
    let mut i = 1;
    while i < {n} {{
        if i < offset {{
            esbmc::assume((v[i - 1] >> 4) <= (v[i] >> 4));
        }}
        i += 1;
    }}
    insertion_sort_shift_left(&mut v[..len], offset, &mut |a: &{t}, b: &{t}| (*a >> 4) < (*b >> 4));
    let mut i = 1;
    while i < {n} {{
        if i < len {{
            assert!((v[i - 1] >> 4) <= (v[i] >> 4));
            if (v[i - 1] >> 4) == (v[i] >> 4) {{
                assert!((v[i - 1] & 15) < (v[i] & 15));
            }}
        }}
        i += 1;
    }}
    let mut seen = 0u32;
    let mut i = 0;
    while i < {n} {{
        if i < len {{
            seen |= 1 << (v[i] & 15);
        }}
        i += 1;
    }}
    assert!(seen == (1u32 << len) - 1);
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


def extra(lib, t):
    out = {}

    def add(name, body):
        out[f"{name}_{t}"] = crate(lib, 9, body)

    def tagged(n):
        # The low nibble tags the input position, so elements with equal keys
        # (the high bits) stay distinguishable and a permutation is checked by
        # a bit set, without a quadratic count.
        elems = ", ".join(f"(esbmc::any_{t}() & !15) | {i}" for i in range(n))
        return f"    let mut v: [{t}; {n}] = [{elems}];\n"

    less = f"&mut |a: &{t}, b: &{t}| (*a >> 4) < (*b >> 4)"

    def check(n, stable):
        tie = ("        if (dst[i] >> 4) == (dst[i + 1] >> 4) {\n"
               "            assert!((dst[i] & 15) < (dst[i + 1] & 15));\n"
               "        }\n") if stable else ""
        return (f"    let mut i = 0;\n    while i < {n - 1} {{\n"
                "        assert!((dst[i] >> 4) <= (dst[i + 1] >> 4));\n"
                f"{tie}        i += 1;\n    }}\n"
                "    let mut seen = 0u32;\n    let mut i = 0;\n"
                f"    while i < {n} {{\n        seen |= 1 << (dst[i] & 15);\n"
                f"        i += 1;\n    }}\n    assert!(seen == {(1 << n) - 1});\n")

    add("sort9_optimal", tagged(9) + f"""    sort9_optimal(&mut v[..], {less});
    let dst = v;
""" + check(9, False))
    add("sort9_optimal_short_fail", tagged(8) + f"    sort9_optimal(&mut v[..], {less});\n")
    add("sort8_stable", tagged(8) + f"""    let mut scratch = [0 as {t}; 8];
    let mut dst = [0 as {t}; 8];
    unsafe {{
        sort8_stable(v.as_mut_ptr(), dst.as_mut_ptr(), scratch.as_mut_ptr(), {less});
    }}
""" + check(8, True))
    add("sort8_stable_short_dst_fail", tagged(8) + f"""    let mut scratch = [0 as {t}; 8];
    let mut dst = [0 as {t}; 7];
    unsafe {{
        sort8_stable(v.as_mut_ptr(), dst.as_mut_ptr(), scratch.as_mut_ptr(), {less});
    }}
""")
    add("sort8_stable_wrong_order_fail", tagged(8) + f"""    let mut scratch = [0 as {t}; 8];
    let mut dst = [0 as {t}; 8];
    unsafe {{
        sort8_stable(v.as_mut_ptr(), dst.as_mut_ptr(), scratch.as_mut_ptr(), {less});
    }}
    assert!((dst[0] >> 4) >= (dst[1] >> 4));
""")
    return out


def extra2(lib, t):
    """sort13_optimal, small_sort_general_with_scratch, small_sort_network."""
    out = {}

    def tagged(n, bits):
        elems = ", ".join(f"(esbmc::any_{t}() & !{(1 << bits) - 1}) | {i}"
                          for i in range(n))
        return f"    let mut v: [{t}; {n}] = [{elems}];\n"

    def less(bits):
        return f"&mut |a: &{t}, b: &{t}| (*a >> {bits}) < (*b >> {bits})"

    def check(n, bits, stable):
        m = (1 << bits) - 1
        tie = (f"            if (v[i] >> {bits}) == (v[i + 1] >> {bits}) {{\n"
               f"                assert!((v[i] & {m}) < (v[i + 1] & {m}));\n"
               "            }\n") if stable else ""
        return (f"    let mut i = 0;\n    while i + 1 < {n} {{\n"
                "        if i + 1 < len {\n"
                f"            assert!((v[i] >> {bits}) <= (v[i + 1] >> {bits}));\n"
                f"{tie}        }}\n        i += 1;\n    }}\n"
                "    let mut seen = 0u32;\n    let mut i = 0;\n"
                f"    while i < {n} {{\n        if i < len {{\n"
                f"            seen |= 1 << (v[i] & {m});\n        }}\n"
                "        i += 1;\n    }\n"
                "    assert!(seen == (1u32 << len) - 1);\n")

    def add(name, n, body):
        out[f"{name}_{t}_{n}"] = crate(lib, n, body)

    bits = 4
    lenv = lambda n: (f"    let len = esbmc::any_usize();\n"
                      f"    esbmc::assume(len <= {n});\n")
    add("sort13_optimal", 13, tagged(13, bits) + "    let len = 13;\n" +
        f"    sort13_optimal(&mut v[..], {less(bits)});\n" + check(13, bits, False))
    add("sort13_optimal_short_fail", 13, tagged(12, bits) +
        f"    sort13_optimal(&mut v[..], {less(bits)});\n")
    add("sort13_optimal_wrong_order_fail", 13, tagged(13, bits) +
        f"    sort13_optimal(&mut v[..], {less(bits)});\n"
        f"    assert!((v[0] >> {bits}) >= (v[1] >> {bits}));\n")
    for n in (8, 16):
        scratch = f"    let mut scratch = [MaybeUninit::<{t}>::uninit(); {n + 16}];\n"
        add("small_sort_general", n, tagged(n, bits) + lenv(n) + scratch +
            f"    small_sort_general_with_scratch(&mut v[..len], &mut scratch[..len + 16], {less(bits)});\n" +
            check(n, bits, True))
        add("small_sort_general_short_scratch_fail", n, tagged(n, bits) + lenv(n) +
            "    esbmc::assume(len >= 2);\n" + scratch +
            f"    small_sort_general_with_scratch(&mut v[..len], &mut scratch[..len + 15], {less(bits)});\n")
        add("small_sort_general_wrong_order_fail", n, tagged(n, bits) + lenv(n) +
            "    esbmc::assume(len >= 2);\n" + scratch +
            f"    small_sort_general_with_scratch(&mut v[..len], &mut scratch[..len + 16], {less(bits)});\n"
            f"    assert!((v[0] >> {bits}) >= (v[1] >> {bits}) && (v[0] >> {bits}) != (v[1] >> {bits}));\n")
    nets = [(8, 4), (13, 4)] if t == "u8" else [(8, 4), (13, 4), (20, 5)]
    for n, b in nets:
        add("small_sort_network", n, tagged(n, b) + lenv(n) +
            f"    small_sort_network(&mut v[..len], {less(b)});\n" + check(n, b, False))
        add("small_sort_network_wrong_order_fail", n, tagged(n, b) + lenv(n) +
            "    esbmc::assume(len >= 2);\n"
            f"    small_sort_network(&mut v[..len], {less(b)});\n"
            f"    assert!((v[0] >> {b}) > (v[1] >> {b}));\n")
    return out


def main():
    src = Path(sys.argv[1]).read_text(encoding="utf-8")
    out = Path(sys.argv[2])
    lib = library(src)
    for t in TYPES:
        for n in SIZES:
            for name, text in crates(lib, n, t).items():
                d = out / name
                d.mkdir(parents=True, exist_ok=True)
                (d / "main.rs").write_text(text, encoding="utf-8")
    for t in TYPES:
        for name, text in extra(lib, t).items():
            d = out / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "main.rs").write_text(text, encoding="utf-8")
    for t in TYPES:
        for name, text in extra2(lib, t).items():
            d = out / name
            d.mkdir(parents=True, exist_ok=True)
            (d / "main.rs").write_text(text, encoding="utf-8")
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
""", encoding="utf-8")


if __name__ == "__main__":
    main()
