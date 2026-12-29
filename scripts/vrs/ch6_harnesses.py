#!/usr/bin/env python3
"""Write native-frontend harness crates for verify-rust-std Challenge 6
(`NonNull`): the public `NonNull<T>` functions of the challenge's success
criteria that are callable without unstable features (sized `T`, plus
`NonNull<[T]>` for the slice functions that are stable).

Each crate is OUT/<name>/main.rs. A `_fail` crate violates the function's
documented safety condition (null, out of bounds, overlap, a dangling pointee)
and must read FAILED; every other crate must read SUCCESSFUL. The pointee
lives in an 8-element array; the index and count are nondeterministic and, in a
pass crate, assumed to satisfy the precondition. These are not Kani's
`proof_for_contract` harnesses: `#[requires]` is `esbmc::assume`, `#[ensures]`
is an assertion.

usage: ch6_harnesses.py OUT
"""
import os
import sys

N = 8
TYPES = ("u8", "u32", "u64")

HEAD = """use core::ptr::NonNull;

fn main() {
    let mut buf = [esbmc::any_{t}(); %d];
    let base = NonNull::new(&raw mut buf as *mut {t}).unwrap();
    let k = esbmc::any_usize();
    esbmc::assume(k <= %d);
    let p = unsafe { base.add(k) };
""" % (N, N)

# name -> (pass body, fail body); None fail = no precondition to violate.
# The copy functions use concrete counts and offsets: a symbolic count over one
# buffer does not finish in 100 s (ptr::copy shows the same).
OPS = {
    "new": ("""    let x = esbmc::any_{t}();
    let mut y = x;
    let q = NonNull::new(&mut y as *mut {t});
    assert!(q.is_some());
    assert!(NonNull::new(core::ptr::null_mut::<{t}>()).is_none());
""", """    assert!(NonNull::new(core::ptr::null_mut::<{t}>()).is_some());
"""),
    "new_unchecked": ("""    let mut y = esbmc::any_{t}();
    let q = unsafe { NonNull::new_unchecked(&mut y as *mut {t}) };
    assert!(q.as_ptr() == &mut y as *mut {t});
""", """    let q = unsafe { NonNull::new_unchecked(core::ptr::null_mut::<{t}>()) };
    let _ = q;
"""),
    "as_ptr": ("""    assert!(p.as_ptr() as usize == base.as_ptr() as usize + k * core::mem::size_of::<{t}>());
""", None),
    "dangling": ("""    let d = NonNull::<{t}>::dangling();
    assert!(!d.as_ptr().is_null());
    assert!(d.as_ptr().is_aligned());
""", None),
    "as_ref": ("""    esbmc::assume(k < %d);
    let r = unsafe { p.as_ref() };
    assert!(*r == buf[k]);
""" % N, """    let d = NonNull::<{t}>::dangling();
    let r = unsafe { d.as_ref() };
    let _ = *r;
"""),
    "as_mut": ("""    esbmc::assume(k < %d);
    let v = esbmc::any_{t}();
    let mut p = p;
    unsafe { *p.as_mut() = v };
    assert!(buf[k] == v);
""" % N, """    let mut d = NonNull::<{t}>::dangling();
    unsafe { *d.as_mut() = 1 };
"""),
    "cast": ("""    let q: NonNull<u8> = p.cast();
    assert!(q.as_ptr() as usize == p.as_ptr() as usize);
    let r: NonNull<{t}> = q.cast();
    assert!(r == p);
""", None),
    "addr": ("""    assert!(p.addr().get() == p.as_ptr() as usize);
""", None),
    "with_addr": ("""    let a = core::num::NonZeroUsize::new(esbmc::any_usize() | 1).unwrap();
    let q = p.with_addr(a);
    assert!(q.addr() == a);
""", None),
    "map_addr": ("""    let q = p.map_addr(|a| a);
    assert!(q == p);
""", None),
    "is_aligned": ("""    assert!(p.is_aligned());
""", None),
    "align_offset": ("""    let o = p.align_offset(core::mem::align_of::<{t}>());
    assert!(o == 0);
""", """    let o = p.align_offset(3);
    let _ = o;
"""),
    "add": ("""    let c = esbmc::any_usize();
    esbmc::assume(c <= %d - k);
    let q = unsafe { p.add(c) };
    assert!(unsafe { q.offset_from(base) } == (k + c) as isize);
""" % N, """    let c = esbmc::any_usize();
    esbmc::assume(c > %d - k && c <= %d);
    let q = unsafe { p.add(c) };
    let _ = q;
""" % (N, 2 * N)),
    "sub": ("""    let c = esbmc::any_usize();
    esbmc::assume(c <= k);
    let q = unsafe { p.sub(c) };
    assert!(unsafe { q.offset_from(base) } == (k - c) as isize);
""", """    let c = esbmc::any_usize();
    esbmc::assume(c > k && c <= %d);
    let q = unsafe { p.sub(c) };
    let _ = q;
""" % (2 * N)),
    "offset": ("""    let c = esbmc::any_isize();
    esbmc::assume(c >= -(k as isize) && c <= (%d - k) as isize);
    let q = unsafe { p.offset(c) };
    assert!(unsafe { q.offset_from(base) } == k as isize + c);
""" % N, """    let c = esbmc::any_isize();
    esbmc::assume(c > (%d - k) as isize && c <= %d);
    let q = unsafe { p.offset(c) };
    let _ = q;
""" % (N, 2 * N)),
    "byte_add": ("""    let c = esbmc::any_usize();
    esbmc::assume(c <= (%d - k) * core::mem::size_of::<{t}>());
    let q = unsafe { p.byte_add(c) };
    assert!(q.as_ptr() as usize == p.as_ptr() as usize + c);
""" % N, """    let c = esbmc::any_usize();
    esbmc::assume(c > (%d - k) * core::mem::size_of::<{t}>() && c <= %d * core::mem::size_of::<{t}>());
    let q = unsafe { p.byte_add(c) };
    let _ = q;
""" % (N, 2 * N)),
    "byte_sub": ("""    let c = esbmc::any_usize();
    esbmc::assume(c <= k * core::mem::size_of::<{t}>());
    let q = unsafe { p.byte_sub(c) };
    assert!(q.as_ptr() as usize == p.as_ptr() as usize - c);
""", """    let c = esbmc::any_usize();
    esbmc::assume(c > k * core::mem::size_of::<{t}>() && c <= %d * core::mem::size_of::<{t}>());
    let q = unsafe { p.byte_sub(c) };
    let _ = q;
""" % (2 * N)),
    "byte_offset": ("""    let c = esbmc::any_isize();
    let sz = core::mem::size_of::<{t}>() as isize;
    esbmc::assume(c >= -(k as isize) * sz && c <= (%d - k) as isize * sz);
    let q = unsafe { p.byte_offset(c) };
    assert!(q.as_ptr() as usize == (p.as_ptr() as usize).wrapping_add(c as usize));
""" % N, """    let c = esbmc::any_isize();
    let sz = core::mem::size_of::<{t}>() as isize;
    esbmc::assume(c > (%d - k) as isize * sz && c <= %d * sz);
    let q = unsafe { p.byte_offset(c) };
    let _ = q;
""" % (N, 2 * N)),
    "offset_from": ("""    let j = esbmc::any_usize();
    esbmc::assume(j <= %d);
    let q = unsafe { base.add(j) };
    assert!(unsafe { p.offset_from(q) } == k as isize - j as isize);
""" % N, """    let mut other = [esbmc::any_{t}(); %d];
    let q = NonNull::new(&raw mut other as *mut {t}).unwrap();
    let d = unsafe { p.offset_from(q) };
    let _ = d;
""" % N),
    "byte_offset_from": ("""    let j = esbmc::any_usize();
    esbmc::assume(j <= %d);
    let q = unsafe { base.add(j) };
    let sz = core::mem::size_of::<{t}>() as isize;
    assert!(unsafe { p.byte_offset_from(q) } == (k as isize - j as isize) * sz);
""" % N, """    let mut other = [esbmc::any_{t}(); %d];
    let q = NonNull::new(&raw mut other as *mut {t}).unwrap();
    let d = unsafe { p.byte_offset_from(q) };
    let _ = d;
""" % N),
    "offset_from_unsigned": ("""    let j = esbmc::any_usize();
    esbmc::assume(j <= k);
    let q = unsafe { base.add(j) };
    assert!(unsafe { p.offset_from_unsigned(q) } == k - j);
""", """    let j = esbmc::any_usize();
    esbmc::assume(j > k && j <= %d);
    let q = unsafe { base.add(j) };
    let d = unsafe { p.offset_from_unsigned(q) };
    let _ = d;
""" % N),
    "read": ("""    esbmc::assume(k < %d);
    assert!(unsafe { p.read() } == buf[k]);
""" % N, """    let d = NonNull::<{t}>::dangling();
    let _ = unsafe { d.read() };
"""),
    "write": ("""    esbmc::assume(k < %d);
    let v = esbmc::any_{t}();
    unsafe { p.write(v) };
    assert!(buf[k] == v);
""" % N, """    let d = NonNull::<{t}>::dangling();
    unsafe { d.write(1) };
"""),
    "read_unaligned": ("""    esbmc::assume(k < %d);
    assert!(unsafe { p.read_unaligned() } == buf[k]);
""" % N, """    let d = NonNull::<{t}>::dangling();
    let _ = unsafe { d.read_unaligned() };
"""),
    "write_unaligned": ("""    esbmc::assume(k < %d);
    let v = esbmc::any_{t}();
    unsafe { p.write_unaligned(v) };
    assert!(buf[k] == v);
""" % N, """    let d = NonNull::<{t}>::dangling();
    unsafe { d.write_unaligned(1) };
"""),
    "read_volatile": ("""    esbmc::assume(k < %d);
    assert!(unsafe { p.read_volatile() } == buf[k]);
""" % N, """    let d = NonNull::<{t}>::dangling();
    let _ = unsafe { d.read_volatile() };
"""),
    "write_volatile": ("""    esbmc::assume(k < %d);
    let v = esbmc::any_{t}();
    unsafe { p.write_volatile(v) };
    assert!(buf[k] == v);
""" % N, """    let d = NonNull::<{t}>::dangling();
    unsafe { d.write_volatile(1) };
"""),
    "replace": ("""    esbmc::assume(k < %d);
    let old = buf[k];
    let v = esbmc::any_{t}();
    assert!(unsafe { p.replace(v) } == old);
    assert!(buf[k] == v);
""" % N, """    let d = NonNull::<{t}>::dangling();
    let _ = unsafe { d.replace(1) };
"""),
    "swap": ("""    esbmc::assume(k < %d);
    let j = esbmc::any_usize();
    esbmc::assume(j < %d);
    let q = unsafe { base.add(j) };
    let (a, b) = (buf[k], buf[j]);
    unsafe { p.swap(q) };
    assert!(buf[k] == b && buf[j] == a);
""" % (N, N), """    let d = NonNull::<{t}>::dangling();
    unsafe { p.swap(d) };
"""),
    "copy_to": ("""    let orig = buf;
    let dst = unsafe { base.add(2) };
    unsafe { base.copy_to(dst, 4) };
    assert!(buf[2] == orig[0] && buf[3] == orig[1] && buf[4] == orig[2] && buf[5] == orig[3]);
""", """    let dst = unsafe { base.add(5) };
    unsafe { base.copy_to(dst, 4) };
"""),
    "copy_to_nonoverlapping": ("""    let mut dst = [esbmc::any_{t}(); %d];
    let q = NonNull::new(&raw mut dst as *mut {t}).unwrap();
    let orig = buf;
    unsafe { base.copy_to_nonoverlapping(q, 4) };
    assert!(dst[0] == orig[0] && dst[3] == orig[3]);
""" % N, """    let dst = unsafe { base.add(2) };
    unsafe { base.copy_to_nonoverlapping(dst, 4) };
"""),
    "copy_from": ("""    let orig = buf;
    let src = unsafe { base.add(2) };
    unsafe { base.copy_from(src, 4) };
    assert!(buf[0] == orig[2] && buf[1] == orig[3] && buf[2] == orig[4] && buf[3] == orig[5]);
""", """    let src = unsafe { base.add(5) };
    unsafe { base.copy_from(src, 4) };
"""),
    "copy_from_nonoverlapping": ("""    let mut src = [esbmc::any_{t}(); %d];
    let q = NonNull::new(&raw mut src as *mut {t}).unwrap();
    let orig = src;
    unsafe { base.copy_from_nonoverlapping(q, 4) };
    assert!(buf[0] == orig[0] && buf[3] == orig[3]);
""" % N, """    let src = unsafe { base.add(2) };
    unsafe { base.copy_from_nonoverlapping(src, 4) };
"""),
    "write_bytes": ("""    let c = esbmc::any_usize();
    esbmc::assume(c <= %d - k);
    unsafe { p.write_bytes(0, c) };
    let i = esbmc::any_usize();
    esbmc::assume(i < c);
    assert!(buf[k + i] == 0);
""" % N, """    let c = esbmc::any_usize();
    esbmc::assume(c > %d - k && c <= %d);
    unsafe { p.write_bytes(0, c) };
""" % (N, 2 * N)),
    "drop_in_place": ("""    esbmc::assume(k < %d);
    unsafe { p.drop_in_place() };
""" % N, """    let d = NonNull::<{t}>::dangling();
    unsafe { d.drop_in_place() };
"""),
}

SLICE = {
    "slice_from_raw_parts": ("""    let s = NonNull::slice_from_raw_parts(base, k);
    assert!(s.len() == k);
    assert!(s.is_empty() == (k == 0));
""", None),
    "len": ("""    let s = NonNull::slice_from_raw_parts(base, k);
    assert!(s.len() == k);
""", None),
    "is_empty": ("""    let s = NonNull::slice_from_raw_parts(base, k);
    assert!(s.is_empty() == (k == 0));
""", None),
}

# Zero-sized pointees, at any byte offset of a buffer or one past its end. An
# access reads no byte but needs an aligned pointer: a `_fail` crate assumes
# that it is not. A `()` is aligned everywhere, so it has no `_fail` crate.
ZST = {
    "unit": ("()", "()", 1),
    "array_u32": ("[u32; 0]", "[]", 4),
    "array_u64": ("[u64; 0]", "[]", 8),
    "align16": ("Align16", "Align16", 16),
}
ZST_OPS = {
    "read": "let _ = p.read();",
    "write": "p.write({v});",
    "swap": "p.swap(q);",
    "swap_second": "q.swap(p);",
}
ZST_CRATE = """use core::ptr::NonNull;

#[allow(dead_code)]
#[repr(align(16))]
struct Align16;

fn main() {
    let mut buf = [esbmc::any_u128(); 2];
    let base = NonNull::new(&raw mut buf as *mut u8).unwrap();
    let k = esbmc::any_usize();
    esbmc::assume(k <= 32 && k % {align} {cmp} 0);
    let p = unsafe { base.add(k) }.cast::<{t}>();
    let mut z: {t} = {v};
    #[allow(unused)]
    let q = NonNull::from(&mut z);
    let orig = buf;
    unsafe { {op} }
    assert!(buf[0] == orig[0] && buf[1] == orig[1]);
}
"""


def zst_crates():
    for name, (t, v, align) in ZST.items():
        for op, call in ZST_OPS.items():
            for suffix, cmp in (("", "=="), ("_fail", "!=")):
                if suffix and align == 1:
                    continue
                src = ZST_CRATE.replace("{op}", call).replace("{t}", t)
                src = src.replace("{v}", v).replace("{cmp}", cmp)
                yield (f"zst_{op}_{name}{suffix}",
                       src.replace("{align}", str(align)))


def main():
    out = sys.argv[1]
    sources = dict(zst_crates())
    for t in TYPES:
        for name, (ok, bad) in {**OPS, **SLICE}.items():
            sources[f"{name}_{t}"] = (HEAD + ok + "}\n").replace("{t}", t)
            if bad is not None:
                sources[f"{name}_{t}_fail"] = (HEAD + bad + "}\n").replace(
                    "{t}", t)
    for name, src in sources.items():
        os.makedirs(os.path.join(out, name), exist_ok=True)
        with open(os.path.join(out, name, "main.rs"), "w",
                  encoding="utf-8") as f:
            f.write(src)
    print(len(sources), "crates in", out)


main()
