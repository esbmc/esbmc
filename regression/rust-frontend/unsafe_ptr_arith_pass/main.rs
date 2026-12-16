struct P {
    a: u16,
    b: u16,
}

fn main() {
    let mut a = [esbmc::any_u32(), esbmc::any_u32(), esbmc::any_u32(), esbmc::any_u32()];
    let first = a;
    let p = &raw mut a as *mut u32;
    let i = esbmc::any_usize();
    esbmc::assume(i <= 4);
    let q = unsafe { p.add(i) };
    if i < 4 {
        assert!(unsafe { *q } == first[i]);
        unsafe { q.write(7) };
        assert!(a[i] == 7);
    }

    let end = unsafe { p.add(4) };
    let last = unsafe { end.sub(1) };
    assert!(unsafe { last.read() } == a[3]);
    let back = unsafe { end.offset(-4) };
    assert!(back == p);
    assert!(unsafe { core::ptr::read(back.add(2)) } == a[2]);

    let s = [P { a: 1, b: 2 }, P { a: 3, b: 4 }];
    let sp = &raw const s as *const P;
    let second = unsafe { sp.add(1) };
    assert!(unsafe { (*second).b } == 4);

    // An offset of zero has no requirement, and neither does a zero-sized
    // pointee.
    let dangling: *const u8;
    {
        let x = 1u8;
        dangling = &raw const x;
    }
    let _ = unsafe { dangling.add(0) };
    let u = ();
    let unit = &raw const u;
    let _ = unsafe { unit.add(5) };
}
