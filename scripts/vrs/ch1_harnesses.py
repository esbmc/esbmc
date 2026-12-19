#!/usr/bin/env python3
"""Write the Challenge 1 (core transmuting methods) harness crates for the
native Rust frontend, one directory per harness, each with a main.rs.

Only the functions of the challenge's table that a crate can call with the
driver's `-Zallow-features` list are written: the unstable ones (`AsciiChar`,
`Alignment`, `MaybeUninit::{array_assume_init, transpose, copy_from_slice}`,
`Iterator::next_chunk`, `iter_next_chunk`, `try_from_fn`, `as_simd`,
`is_aligned_to`, `Step` methods called by name) are rejected by rustc before
the frontend sees them.

Groups: `char::from_u32` and `TryFrom<u32>`, `from_u32_unchecked`,
`char::from_digit`, `From<u8>`, `len_utf8`/`len_utf16`, `encode_utf8`,
`encode_utf16` (`encode_utf16_raw`), `Chars::next`/`next_back`/`count`
(`do_count_chars`), `str::as_bytes`, `make_ascii_lowercase`/`uppercase`,
`Layout::from_size_align` and `_unchecked`, `Ipv6Addr::new`/`segments`,
`[T; N]::into_iter`, `<[T]>::align_to`/`align_to_mut`, `[u8]::contains`
(`memchr`), `iter().rposition` (`memrchr`), char ranges (`Step`), and raw
pointer `is_aligned`.

Slice and string harnesses use arrays of at most 4 elements: they are bounded,
and the ledger labels them so. The scalar ones (`char`, `Layout`, `Ipv6Addr`)
cover every input. These are not Kani's contracts, and CBMC and Kani were not
run: "expected" is the verdict the documented behaviour gives (`_fail` crates
violate one documented safety condition or assert a false property).

No code is copied from core.

usage: ch1_harnesses.py <output directory>
"""
import sys
from pathlib import Path

C = {}


def add(name, body, pre=""):
    C[name] = pre + body.strip("\n") + "\n"


# char::from_u32 / TryFrom<u32> ------------------------------------------------
add("char_from_u32", """
fn main() {
    let x = esbmc::any_u32();
    let valid = x < 0xD800 || (x >= 0xE000 && x <= 0x10FFFF);
    match char::from_u32(x) {
        Some(c) => {
            assert!(valid);
            assert!(c as u32 == x);
        }
        None => assert!(!valid),
    }
}
""")
add("char_from_u32_fail", """
fn main() {
    let x = esbmc::any_u32();
    assert!(char::from_u32(x).is_some());
}
""")
add("char_try_from_u32", """
fn main() {
    let x = esbmc::any_u32();
    let valid = x < 0xD800 || (x >= 0xE000 && x <= 0x10FFFF);
    let r = char::try_from(x);
    assert!(r.is_ok() == valid);
    if let Ok(c) = r {
        assert!(c as u32 == x);
    }
}
""")
add("char_from_u32_unchecked", """
fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xD800 || (x >= 0xE000 && x <= 0x10FFFF));
    let c = unsafe { char::from_u32_unchecked(x) };
    assert!(c as u32 == x);
}
""")
add("char_from_u32_unchecked_surrogate_fail", """
fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x >= 0xD800 && x < 0xE000);
    let c = unsafe { char::from_u32_unchecked(x) };
    assert!(c as u32 == x);
}
""")
add("char_from_u32_unchecked_toolarge_fail", """
fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x > 0x10FFFF);
    let c = unsafe { char::from_u32_unchecked(x) };
    assert!(c as u32 == x);
}
""")
add("char_from_u8", """
fn main() {
    let b = esbmc::any_u8();
    let c = char::from(b);
    assert!(c as u32 == b as u32);
    assert!(u8::try_from(c).unwrap() == b);
}
""")
add("char_from_digit", """
fn main() {
    let d = esbmc::any_u32();
    let radix = esbmc::any_u32();
    esbmc::assume(radix >= 2 && radix <= 36);
    match char::from_digit(d, radix) {
        Some(c) => {
            assert!(d < radix);
            assert!(c.to_digit(radix) == Some(d));
        }
        None => assert!(d >= radix),
    }
}
""")
add("char_from_digit_radix_fail", """
fn main() {
    let d = esbmc::any_u32();
    let radix = esbmc::any_u32();
    esbmc::assume(radix > 36);
    let _ = char::from_digit(d, radix);
}
""")
add("char_len_utf", """
fn main() {
    let c = esbmc::any_char();
    let n = c as u32;
    let l8 = if n < 0x80 { 1 } else if n < 0x800 { 2 } else if n < 0x10000 { 3 } else { 4 };
    assert!(c.len_utf8() == l8);
    assert!(c.len_utf16() == if n < 0x10000 { 1 } else { 2 });
}
""")
add("char_encode_utf8", """
fn main() {
    let c = esbmc::any_char();
    let mut buf = [0u8; 4];
    let s = c.encode_utf8(&mut buf);
    assert!(s.len() == c.len_utf8());
    assert!(s.chars().next() == Some(c));
}
""")
add("char_encode_utf8_short_fail", """
fn main() {
    let c = esbmc::any_char();
    let mut buf = [0u8; 2];
    esbmc::assume(c as u32 >= 0x800);
    let _ = c.encode_utf8(&mut buf);
}
""")
add("char_encode_utf16", """
fn main() {
    let c = esbmc::any_char();
    let mut buf = [0u16; 2];
    let s = c.encode_utf16(&mut buf);
    assert!(s.len() == c.len_utf16());
    let n = c as u32;
    if n < 0x10000 {
        assert!(s[0] as u32 == n);
    } else {
        let m = n - 0x10000;
        assert!(s[0] as u32 == 0xD800 + (m >> 10));
        assert!(s[1] as u32 == 0xDC00 + (m & 0x3FF));
    }
}
""")
add("char_encode_utf16_short_fail", """
fn main() {
    let c = esbmc::any_char();
    let mut buf = [0u16; 1];
    esbmc::assume(c as u32 >= 0x10000);
    let _ = c.encode_utf16(&mut buf);
}
""")
add("char_ascii_case", """
fn main() {
    let c = esbmc::any_char();
    let l = c.to_ascii_lowercase();
    let u = c.to_ascii_uppercase();
    assert!(l.is_ascii() == c.is_ascii());
    if c.is_ascii_uppercase() {
        assert!(l as u32 == c as u32 + 32);
    } else {
        assert!(l == c);
    }
    if c.is_ascii_lowercase() {
        assert!(u as u32 == c as u32 - 32);
    } else {
        assert!(u == c);
    }
}
""")
add("u8_ascii_case", """
fn main() {
    let b = esbmc::any_u8();
    let l = b.to_ascii_lowercase();
    assert!((b >= b'A' && b <= b'Z') == (l != b));
    assert!(l.to_ascii_uppercase() == b.to_ascii_uppercase());
}
""")
add("char_step_forward", """
fn main() {
    let mut n = 0u32;
    for c in '\\u{D7FE}'..='\\u{E001}' {
        assert!(c as u32 != 0xD800 && c as u32 != 0xDFFF);
        n += 1;
    }
    assert!(n == 4);
}
""")
add("char_step_rev", """
fn main() {
    let mut last = 0u32;
    for c in ('\\u{D7FE}'..='\\u{E001}').rev() {
        last = c as u32;
        assert!((c as u32) < 0xD800 || c as u32 >= 0xE000);
    }
    assert!(last == 0xD7FE);
}
""")
add("char_step_count_fail", """
fn main() {
    let n = ('\\u{D7FE}'..='\\u{E001}').count();
    assert!(n == 6);
}
""")

# Chars, str::as_bytes, make_ascii_* ---------------------------------------
STRS = {"ascii": '"abc"', "two": '"a\\u{e9}"', "three": '"\\u{20ac}x"', "four": '"\\u{1F600}"'}
for k, lit in STRS.items():
    add(f"chars_next_{k}", f"""
fn main() {{
    let s = {lit};
    let mut it = s.chars();
    let mut n = 0usize;
    let mut bytes = 0usize;
    while let Some(c) = it.next() {{
        n += 1;
        bytes += c.len_utf8();
    }}
    assert!(bytes == s.len());
    assert!(n == s.chars().count());
}}
""")
    add(f"chars_next_back_{k}", f"""
fn main() {{
    let s = {lit};
    let mut f = s.chars();
    let mut b = s.chars();
    let mut fw = [0u32; 4];
    let mut n = 0usize;
    while let Some(c) = f.next() {{
        fw[n] = c as u32;
        n += 1;
    }}
    let mut i = n;
    while let Some(c) = b.next_back() {{
        i -= 1;
        assert!(fw[i] == c as u32);
    }}
    assert!(i == 0);
}}
""")
    add(f"str_as_bytes_{k}", f"""
fn main() {{
    let s = {lit};
    let b = s.as_bytes();
    assert!(b.len() == s.len());
    let mut i = 0;
    while i < b.len() {{
        assert!(b[i] == s.as_bytes()[i]);
        i += 1;
    }}
}}
""")
add("chars_count_fail", """
fn main() {
    assert!("\\u{20ac}x".chars().count() == 3);
}
""")
add("str_from_utf8_mut_make_ascii", """
fn main() {
    let mut buf = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(buf[0] < 0x80 && buf[1] < 0x80 && buf[2] < 0x80);
    let copy = buf;
    let s = std::str::from_utf8_mut(&mut buf).unwrap();
    s.make_ascii_lowercase();
    let mut i = 0;
    while i < 3 {
        assert!(buf[i] == copy[i].to_ascii_lowercase());
        i += 1;
    }
}
""")
add("str_from_utf8_mut_make_ascii_upper", """
fn main() {
    let mut buf = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(buf[0] < 0x80 && buf[1] < 0x80 && buf[2] < 0x80);
    let copy = buf;
    let s = std::str::from_utf8_mut(&mut buf).unwrap();
    s.make_ascii_uppercase();
    let mut i = 0;
    while i < 3 {
        assert!(buf[i] == copy[i].to_ascii_uppercase());
        i += 1;
    }
}
""")
add("str_make_ascii_wrong_fail", """
fn main() {
    let mut buf = [esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(buf[0] < 0x80 && buf[1] < 0x80);
    let copy = buf;
    let s = std::str::from_utf8_mut(&mut buf).unwrap();
    s.make_ascii_lowercase();
    assert!(buf[0] == copy[0]);
}
""")
add("slice_make_ascii_lowercase", """
fn main() {
    let mut buf = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let copy = buf;
    buf.make_ascii_lowercase();
    let mut i = 0;
    while i < 3 {
        assert!(buf[i] == copy[i].to_ascii_lowercase());
        i += 1;
    }
}
""")

# Layout ---------------------------------------------------------------------
add("layout_from_size_align", """
use std::alloc::Layout;

fn main() {
    let size = esbmc::any_usize();
    let align = esbmc::any_usize();
    let pow2 = align != 0 && (align & (align - 1)) == 0;
    let fits = pow2 && size <= (isize::MAX as usize) - (align - 1);
    match Layout::from_size_align(size, align) {
        Ok(l) => {
            assert!(fits);
            assert!(l.size() == size);
            assert!(l.align() == align);
        }
        Err(_) => assert!(!fits),
    }
}
""")
add("layout_from_size_align_unchecked", """
use std::alloc::Layout;

fn main() {
    let size = esbmc::any_usize();
    let shift = esbmc::any_u32();
    esbmc::assume(shift < 63);
    let align = 1usize << shift;
    esbmc::assume(size <= (isize::MAX as usize) - (align - 1));
    let l = unsafe { Layout::from_size_align_unchecked(size, align) };
    assert!(l.size() == size);
    assert!(l.align() == align);
}
""")
add("layout_from_size_align_unchecked_zero_align_fail", """
use std::alloc::Layout;

fn main() {
    let size = esbmc::any_usize();
    esbmc::assume(size < 1000);
    let l = unsafe { Layout::from_size_align_unchecked(size, 0) };
    let _ = l.size();
}
""")
add("layout_from_size_align_unchecked_not_pow2_fail", """
use std::alloc::Layout;

fn main() {
    let size = esbmc::any_usize();
    esbmc::assume(size < 1000);
    let l = unsafe { Layout::from_size_align_unchecked(size, 3) };
    let _ = l.size();
}
""")
add("layout_from_size_align_unchecked_overflow_fail", """
use std::alloc::Layout;

fn main() {
    let l = unsafe { Layout::from_size_align_unchecked(usize::MAX, 8) };
    let _ = l.size();
}
""")
add("layout_new_array", """
use std::alloc::Layout;

fn main() {
    let n = esbmc::any_usize();
    match Layout::array::<u32>(n) {
        Ok(l) => {
            assert!(n <= (isize::MAX as usize) / 4);
            assert!(l.size() == n * 4);
            assert!(l.align() == 4);
        }
        Err(_) => assert!(n > (isize::MAX as usize) / 4),
    }
}
""")

# Ipv6Addr ---------------------------------------------------------------------
add("ipv6_new_segments", """
use std::net::Ipv6Addr;

fn main() {
    let s = [esbmc::any_u16(), esbmc::any_u16(), esbmc::any_u16(), esbmc::any_u16(),
             esbmc::any_u16(), esbmc::any_u16(), esbmc::any_u16(), esbmc::any_u16()];
    let a = Ipv6Addr::new(s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
    assert!(a.segments() == s);
}
""")
add("ipv6_octets", """
use std::net::Ipv6Addr;

fn main() {
    let a = esbmc::any_u16();
    let b = esbmc::any_u16();
    let ip = Ipv6Addr::new(a, b, 0, 0, 0, 0, 0, 1);
    let o = ip.octets();
    assert!(o[0] == (a >> 8) as u8 && o[1] == a as u8);
    assert!(o[2] == (b >> 8) as u8 && o[3] == b as u8);
    assert!(o[15] == 1);
    assert!(Ipv6Addr::from(o) == ip);
}
""")
add("ipv6_segments_wrong_fail", """
use std::net::Ipv6Addr;

fn main() {
    let a = esbmc::any_u16();
    let ip = Ipv6Addr::new(a, 0, 0, 0, 0, 0, 0, 1);
    assert!(ip.segments()[7] == 0);
}
""")

# array into_iter ------------------------------------------------------------
add("array_into_iter", """
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut it = a.into_iter();
    assert!(it.len() == 3);
    assert!(it.next() == Some(a[0]));
    assert!(it.next_back() == Some(a[2]));
    assert!(it.len() == 1);
    assert!(it.next() == Some(a[1]));
    assert!(it.next().is_none());
}
""")
add("array_into_iter_sum", """
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let mut s = 0u32;
    for x in a {
        s += x as u32;
    }
    assert!(s == a[0] as u32 + a[1] as u32 + a[2] as u32);
}
""")
add("array_into_iter_wrong_fail", """
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let mut it = a.into_iter();
    assert!(it.next_back() == Some(a[0]));
}
""")
add("array_from_fn", """
fn main() {
    let k = esbmc::any_u8();
    let a: [u16; 4] = std::array::from_fn(|i| i as u16 + k as u16);
    let mut i = 0;
    while i < 4 {
        assert!(a[i] == i as u16 + k as u16);
        i += 1;
    }
}
""")

# slice::align_to ------------------------------------------------------------
for t, sz in (("u16", 2), ("u32", 4), ("u64", 8)):
    add(f"slice_align_to_{t}", f"""
fn main() {{
    let buf = [esbmc::any_u8(); 16];
    let (pre, mid, suf) = unsafe {{ buf.align_to::<{t}>() }};
    assert!(pre.len() + mid.len() * {sz} + suf.len() == 16);
    assert!(mid.as_ptr() as usize % {sz} == 0);
    assert!(suf.len() < {sz});
}}
""")
    add(f"slice_align_to_mut_{t}", f"""
fn main() {{
    let mut buf = [esbmc::any_u8(); 16];
    let (pre, mid, suf) = unsafe {{ buf.align_to_mut::<{t}>() }};
    assert!(pre.len() + mid.len() * {sz} + suf.len() == 16);
    assert!(suf.len() < {sz});
}}
""")
add("slice_align_to_wrong_fail", """
fn main() {
    let buf = [esbmc::any_u8(); 16];
    let (pre, mid, suf) = unsafe { buf.align_to::<u32>() };
    assert!(pre.len() + mid.len() + suf.len() == 16);
}
""")

# memchr / memrchr -----------------------------------------------------------
add("u8_slice_contains", """
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let x = esbmc::any_u8();
    let c = a.contains(&x);
    assert!(c == (a[0] == x || a[1] == x || a[2] == x || a[3] == x));
}
""")
add("u8_slice_contains_wrong_fail", """
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let x = esbmc::any_u8();
    assert!(a.contains(&x) == (a[0] == x));
}
""")
add("u8_rposition", """
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let x = esbmc::any_u8();
    let r = a.iter().rposition(|&b| b == x);
    match r {
        Some(i) => {
            assert!(a[i] == x);
            if i < 3 {
                assert!(a[3] != x);
            }
            if i < 2 {
                assert!(a[2] != x);
            }
            if i < 1 {
                assert!(a[1] != x);
            }
        }
        None => assert!(!a.contains(&x)),
    }
}
""")
add("str_find_char", """
fn main() {
    let s = "ab\\u{e9}c";
    let c = esbmc::any_char();
    match s.find(c) {
        Some(i) => assert!(s[i..].starts_with(c)),
        None => assert!(!s.contains(c)),
    }
}
""")

# raw pointer is_aligned -----------------------------------------------------
add("ptr_is_aligned", """
fn main() {
    let x = esbmc::any_u64();
    let p: *const u64 = &x;
    assert!(p.is_aligned());
    let q = p as *const u8;
    assert!(q.is_aligned());
}
""")
add("ptr_is_aligned_odd_fail", """
fn main() {
    let a = [0u8; 8];
    let p = unsafe { a.as_ptr().add(1) } as *const u16;
    let q = a.as_ptr() as *const u16;
    assert!(p.is_aligned() == q.is_aligned());
}
""")

# transmute -------------------------------------------------------------------
add("transmute_u32_char_valid", """
fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xD800 || (x >= 0xE000 && x <= 0x10FFFF));
    let c: char = unsafe { std::mem::transmute(x) };
    assert!(c as u32 == x);
}
""")
add("transmute_u32_char_invalid_fail", """
fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x >= 0xD800 && x < 0xE000);
    let c: char = unsafe { std::mem::transmute(x) };
    assert!(c as u32 == x);
}
""")
add("transmute_u8_bool_invalid_fail", """
fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x > 1);
    let b: bool = unsafe { std::mem::transmute(x) };
    assert!(b || !b);
}
""")
add("transmute_u8_bool_valid", """
fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x <= 1);
    let b: bool = unsafe { std::mem::transmute(x) };
    assert!(b == (x == 1));
}
""")
add("transmute_array_u32", """
fn main() {
    let x = esbmc::any_u32();
    let a: [u8; 4] = unsafe { std::mem::transmute(x) };
    assert!(a == x.to_ne_bytes());
    let y: u32 = unsafe { std::mem::transmute(a) };
    assert!(y == x);
}
""")
add("transmute_u8_enum_invalid_fail", """
#[derive(Clone, Copy, PartialEq)]
enum E {
    A,
    B,
    C,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x >= 3);
    let e: E = unsafe { std::mem::transmute(x) };
    assert!(e == E::A || e == E::B || e == E::C);
}
""")
add("transmute_u8_enum_valid", """
#[derive(Clone, Copy, PartialEq)]
enum E {
    A,
    B,
    C,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 3);
    let e: E = unsafe { std::mem::transmute(x) };
    assert!(e == E::A || e == E::B || e == E::C);
}
""")
add("transmute_ref_to_ptr", """
fn main() {
    let x = esbmc::any_u32();
    let r: &u32 = &x;
    let p: *const u32 = unsafe { std::mem::transmute(r) };
    assert!(unsafe { *p } == x);
}
""")
add("transmute_unchecked_same_size", """
fn main() {
    let x = esbmc::any_u16();
    let y: i16 = unsafe { std::mem::transmute(x) };
    assert!(y as u16 == x);
}
""")
add("transmute_copy_array", """
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let x: u16 = unsafe { std::mem::transmute_copy(&a) };
    assert!(x == u16::from_ne_bytes(a));
}
""")

# MaybeUninit (stable parts) ---------------------------------------------------
add("maybe_uninit_write_assume_init", """
use std::mem::MaybeUninit;

fn main() {
    let v = esbmc::any_u32();
    let mut m = MaybeUninit::<u32>::uninit();
    m.write(v);
    let r = unsafe { m.assume_init() };
    assert!(r == v);
}
""")
add("maybe_uninit_uninit_read_fail", """
use std::mem::MaybeUninit;

fn main() {
    let m = MaybeUninit::<u32>::uninit();
    let r = unsafe { m.assume_init() };
    assert!(r == r);
}
""")
add("maybe_uninit_array", """
use std::mem::MaybeUninit;

fn main() {
    let mut a: [MaybeUninit<u8>; 3] = [MaybeUninit::uninit(); 3];
    let mut i = 0;
    while i < 3 {
        a[i].write(i as u8);
        i += 1;
    }
    let r: [u8; 3] = unsafe { std::mem::transmute(a) };
    assert!(r[0] == 0 && r[1] == 1 && r[2] == 2);
}
""")
add("maybe_uninit_array_partial_fail", """
use std::mem::MaybeUninit;

fn main() {
    let mut a: [MaybeUninit<u8>; 3] = [MaybeUninit::uninit(); 3];
    a[0].write(1);
    a[1].write(2);
    let r: [u8; 3] = unsafe { std::mem::transmute(a) };
    assert!(r[0] == 1);
}
""")


def main():
    out = Path(sys.argv[1])
    for name, text in C.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "main.rs").write_text(text)
    print(len(C), "crates")


if __name__ == "__main__":
    main()
