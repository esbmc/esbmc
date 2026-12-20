struct P {
    a: u16,
    b: u16,
}

fn main() {
    let mut a = [esbmc::any_u32(), 1, 2, esbmc::any_u32()];
    let first = a;
    let p = &raw mut a as *mut u32;
    let i = esbmc::any_usize();
    esbmc::assume(i <= 4);

    // A byte offset of `4 * i` is the element offset `i`.
    let q = unsafe { p.byte_add(4 * i) };
    assert!(q == unsafe { p.add(i) });
    if i < 4 {
        assert!(unsafe { *q } == first[i]);
        unsafe { q.write(7) };
        assert!(a[i] == 7);
    }

    let end = unsafe { p.byte_add(16) };
    assert!(end == unsafe { p.add(4) });
    let last = unsafe { end.byte_sub(4) };
    assert!(last == unsafe { p.add(3) });
    let back = unsafe { end.byte_offset(-16) };
    assert!(back == p);
    assert!(unsafe { end.byte_offset_from(p) } == 16);
    assert!(unsafe { p.byte_offset_from(end) } == -16);
    assert!(unsafe { q.byte_offset_from(p) } == 4 * i as isize);

    // The byte offset need not be a multiple of the element size.
    let mid = unsafe { p.byte_add(1) };
    assert!(unsafe { mid.byte_sub(1) } == p);
    assert!(unsafe { mid.byte_offset_from(p) } == 1);

    let c = &raw const a as *const u32;
    assert!(unsafe { c.byte_add(8) } == unsafe { c.add(2) });
    assert!(unsafe { c.byte_offset(8) } == unsafe { c.add(2) });
    assert!(unsafe { c.byte_add(8).byte_offset_from(c) } == 8);

    let s = [P { a: 1, b: 2 }, P { a: 3, b: 4 }];
    let sp = &raw const s as *const P;
    let second = unsafe { sp.byte_add(4) };
    assert!(unsafe { (*second).b } == 4);

    // A byte offset of zero has no requirement.
    let dangling: *const u8;
    {
        let x = 1u8;
        dangling = &raw const x;
    }
    let _ = unsafe { dangling.byte_add(0) };
}
