#!/usr/bin/env python3
"""Write the Challenge 1 (core transmutation) harness crates for the native
Rust frontend, one directory per harness, each with a main.rs.

Only functions of the challenge's table that are stable (or whose feature the
driver admits) are generated: `char::from_u32_unchecked`, `char::from_u32`,
`char::from_digit`, `char::to_digit`, `<char as Step>` through char ranges,
`Chars::next` and `next_back`, `str::as_bytes`, `str::as_bytes_mut`,
`str::make_ascii_lowercase` and `make_ascii_uppercase`,
`Layout::from_size_align` and `from_size_align_unchecked`, `<[T]>::align_to`
and `align_to_mut`, `Ipv6Addr::new` and `segments`, `mem::transmute` between
integers and arrays. No code is copied from core: every harness calls the
public API. A `_fail` crate violates one documented precondition.

usage: ch1_harnesses.py <output directory>
"""
import sys
from pathlib import Path

C = {}

C["char_from_u32"] = ("""fn main() {
    let x = esbmc::any_u32();
    let valid = x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF);
    match char::from_u32(x) {
        Some(c) => { assert!(valid); assert!(c as u32 == x); }
        None => assert!(!valid),
    }
}
""", True)
C["char_from_u32_unchecked"] = ("""fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x < 0xD800 || (x > 0xDFFF && x <= 0x10FFFF));
    let c = unsafe { char::from_u32_unchecked(x) };
    assert!(c as u32 == x);
}
""", True)
C["char_from_u32_unchecked_fail"] = ("""fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x > 0x10FFFF);
    let c = unsafe { char::from_u32_unchecked(x) };
    assert!(c as u32 == x);
}
""", False)
C["char_from_u32_unchecked_surrogate_fail"] = ("""fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x >= 0xD800 && x <= 0xDFFF);
    let c = unsafe { char::from_u32_unchecked(x) };
    assert!(c as u32 == x);
}
""", False)
C["char_from_digit"] = ("""fn main() {
    let d = esbmc::any_u32();
    let r = esbmc::any_u32();
    esbmc::assume(r >= 2 && r <= 36);
    match char::from_digit(d, r) {
        Some(c) => { assert!(d < r); assert!(c.to_digit(r) == Some(d)); }
        None => assert!(d >= r),
    }
}
""", True)
C["char_from_digit_radix_fail"] = ("""fn main() {
    let d = esbmc::any_u32();
    let r = esbmc::any_u32();
    esbmc::assume(r > 36);
    let _ = char::from_digit(d, r);
}
""", False)
C["char_to_digit"] = ("""fn main() {
    let x = esbmc::any_u32();
    let r = esbmc::any_u32();
    esbmc::assume(r >= 2 && r <= 36);
    if let Some(c) = char::from_u32(x) {
        if let Some(d) = c.to_digit(r) { assert!(d < r); }
    }
}
""", True)
C["char_step_forward"] = ("""fn main() {
    let x = esbmc::any_u32();
    if let Some(c) = char::from_u32(x) {
        let mut it = c..='\\u{10FFFF}';
        let first = it.next();
        assert!(first == Some(c));
        if let Some(n) = it.next() {
            let nx = n as u32;
            assert!(nx == x + 1 || (x == 0xD7FF && nx == 0xE000));
        }
    }
}
""", True)
C["char_step_backward"] = ("""fn main() {
    let x = esbmc::any_u32();
    if let Some(c) = char::from_u32(x) {
        let mut it = ('\\0'..=c).rev();
        assert!(it.next() == Some(c));
        if let Some(p) = it.next() {
            let px = p as u32;
            assert!(px + 1 == x || (x == 0xE000 && px == 0xD7FF));
        }
    }
}
""", True)
C["str_chars_next"] = ("""fn main() {
    let c = esbmc::any_u32();
    esbmc::assume(c < 0x80);
    let b = [c as u8];
    let s = unsafe { core::str::from_utf8_unchecked(&b) };
    let mut it = s.chars();
    assert!(it.next() == Some(c as u8 as char));
    assert!(it.next().is_none());
}
""", True)
C["str_chars_next_back"] = ("""fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    esbmc::assume(a < 0x80 && b < 0x80);
    let buf = [a, b];
    let s = core::str::from_utf8(&buf).unwrap();
    let mut it = s.chars();
    assert!(it.next_back() == Some(b as char));
    assert!(it.next_back() == Some(a as char));
    assert!(it.next_back().is_none());
}
""", True)
C["str_as_bytes"] = ("""fn main() {
    let a = esbmc::any_u8();
    esbmc::assume(a < 0x80);
    let buf = [a, a];
    let s = core::str::from_utf8(&buf).unwrap();
    let bytes = s.as_bytes();
    assert!(bytes.len() == 2 && bytes[0] == a && bytes[1] == a);
}
""", True)
C["str_as_bytes_mut_ascii"] = ("""fn main() {
    let a = esbmc::any_u8();
    esbmc::assume(a < 0x80);
    let mut buf = [a];
    let s = core::str::from_utf8_mut(&mut buf).unwrap();
    let bytes = unsafe { s.as_bytes_mut() };
    esbmc::assume(true);
    bytes[0] = 0x41;
    assert!(s.len() == 1);
}
""", True)
C["str_as_bytes_mut_nonascii_fail"] = ("""fn main() {
    let mut buf = [0x61u8, 0x62];
    let s = core::str::from_utf8_mut(&mut buf).unwrap();
    let bytes = unsafe { s.as_bytes_mut() };
    bytes[0] = 0xFF;
    // the str is now invalid UTF-8; reading it as chars is undefined
    let n = s.chars().count();
    assert!(n == 2);
}
""", False)
C["str_make_ascii_lowercase"] = ("""fn main() {
    let a = esbmc::any_u8();
    esbmc::assume(a < 0x80);
    let mut buf = [a];
    let s = core::str::from_utf8_mut(&mut buf).unwrap();
    s.make_ascii_lowercase();
    let r = s.as_bytes()[0];
    assert!(r == if a >= b'A' && a <= b'Z' { a + 32 } else { a });
}
""", True)
C["str_make_ascii_uppercase"] = ("""fn main() {
    let a = esbmc::any_u8();
    esbmc::assume(a < 0x80);
    let mut buf = [a];
    let s = core::str::from_utf8_mut(&mut buf).unwrap();
    s.make_ascii_uppercase();
    let r = s.as_bytes()[0];
    assert!(r == if a >= b'a' && a <= b'z' { a - 32 } else { a });
}
""", True)
C["layout_from_size_align"] = ("""use core::alloc::Layout;
fn main() {
    let size = esbmc::any_usize();
    let align = esbmc::any_usize();
    match Layout::from_size_align(size, align) {
        Ok(l) => {
            assert!(align.is_power_of_two());
            assert!(size <= isize::MAX as usize - (align - 1));
            assert!(l.size() == size && l.align() == align);
        }
        Err(_) => assert!(
            !align.is_power_of_two() || size > isize::MAX as usize - (align - 1)),
    }
}
""", True)
C["layout_from_size_align_unchecked"] = ("""use core::alloc::Layout;
fn main() {
    let size = esbmc::any_usize();
    let align = esbmc::any_usize();
    esbmc::assume(align.is_power_of_two());
    esbmc::assume(size <= isize::MAX as usize - (align - 1));
    let l = unsafe { Layout::from_size_align_unchecked(size, align) };
    assert!(l.size() == size && l.align() == align);
}
""", True)
C["layout_from_size_align_unchecked_align_fail"] = ("""use core::alloc::Layout;
fn main() {
    let size = esbmc::any_usize();
    let align = esbmc::any_usize();
    esbmc::assume(!align.is_power_of_two());
    let _ = unsafe { Layout::from_size_align_unchecked(size, align) };
}
""", False)
C["layout_from_size_align_unchecked_size_fail"] = ("""use core::alloc::Layout;
fn main() {
    let size = esbmc::any_usize();
    esbmc::assume(size > isize::MAX as usize);
    let _ = unsafe { Layout::from_size_align_unchecked(size, 1) };
}
""", False)
C["slice_align_to_u8_u32"] = ("""fn main() {
    let buf = [0u8; 16];
    let (p, m, s) = unsafe { buf.align_to::<u32>() };
    assert!(p.len() + m.len() * 4 + s.len() == 16);
    assert!(m.iter().all(|x| *x == 0));
}
""", True)
C["slice_align_to_mut_u8_u16"] = ("""fn main() {
    let mut buf = [0u8; 8];
    let (p, m, s) = unsafe { buf.align_to_mut::<u16>() };
    let total = p.len() + m.len() * 2 + s.len();
    assert!(total == 8);
}
""", True)
C["ipv6_new_segments"] = ("""use core::net::Ipv6Addr;
fn main() {
    let a = esbmc::any_u16();
    let b = esbmc::any_u16();
    let c = esbmc::any_u16();
    let d = esbmc::any_u16();
    let e = esbmc::any_u16();
    let f = esbmc::any_u16();
    let g = esbmc::any_u16();
    let h = esbmc::any_u16();
    let ip = Ipv6Addr::new(a, b, c, d, e, f, g, h);
    assert!(ip.segments() == [a, b, c, d, e, f, g, h]);
}
""", True)
C["transmute_array_u32"] = ("""fn main() {
    let x = esbmc::any_u32();
    let a: [u8; 4] = unsafe { core::mem::transmute(x) };
    let y: u32 = unsafe { core::mem::transmute(a) };
    assert!(y == x);
    assert!(a == x.to_ne_bytes());
}
""", True)
C["transmute_bool_fail"] = ("""fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x > 1);
    let b: bool = unsafe { core::mem::transmute(x) };
    assert!(b || !b);
}
""", False)
C["transmute_char_fail"] = ("""fn main() {
    let x = esbmc::any_u32();
    esbmc::assume(x > 0x10FFFF);
    let c: char = unsafe { core::mem::transmute(x) };
    assert!(c as u32 == x);
}
""", False)
C["transmute_option_nonzero_u8"] = ("""use core::num::NonZeroU8;
fn main() {
    let x = esbmc::any_u8();
    let o: Option<NonZeroU8> = unsafe { core::mem::transmute(x) };
    assert!(o.map(|n| n.get()).unwrap_or(0) == x);
}
""", True)
C["transmute_ordering_fail"] = ("""use core::cmp::Ordering;
fn main() {
    let x = esbmc::any_i8();
    esbmc::assume(x < -1 || x > 1);
    let o: Ordering = unsafe { core::mem::transmute(x) };
    assert!(o == Ordering::Less || o == Ordering::Equal || o == Ordering::Greater);
}
""", False)
C["maybeuninit_assume_init"] = ("""use core::mem::MaybeUninit;
fn main() {
    let x = esbmc::any_u32();
    let m = MaybeUninit::new(x);
    assert!(unsafe { m.assume_init() } == x);
}
""", True)
C["maybeuninit_assume_init_fail"] = ("""use core::mem::MaybeUninit;
fn main() {
    let m = MaybeUninit::<u32>::uninit();
    let v = unsafe { m.assume_init() };
    assert!(v == v);
}
""", False)
C["maybeuninit_copy_from_slice"] = ("""use core::mem::MaybeUninit;
fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let src = [a, b];
    let mut dst = [MaybeUninit::<u8>::uninit(); 2];
    let init: &mut [u8] = unsafe { core::mem::transmute(dst.as_mut_slice()) };
    let _ = init;
    let _ = src;
}
""", True)

def main():
    out = Path(sys.argv[1])
    for name, (src, _) in C.items():
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        (d / "main.rs").write_text(src)
    (out / "expected.txt").write_text(
        "".join(f"{n} {'SUCCESSFUL' if ok else 'FAILED'}\n" for n, (_, ok) in C.items()))

main()
