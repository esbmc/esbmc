#[derive(Clone, Copy)]
struct P {
    a: u8,
    b: u32,
}

#[derive(Clone, Copy)]
struct Wide {
    flag: bool,
    value: u128,
    tail: u8,
}

fn second(p: *const P) -> P {
    unsafe { *p.add(1) }
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u32();
    let s = [P { a: x, b: y }, P { a: x, b: y }];
    let v = unsafe { *(&raw const s[1]) };
    assert!(v.b == y && v.a == x);
    let w = second(&raw const s[0]);
    assert!(w.b == y && w.a == x);
    assert!(core::mem::size_of::<P>() == 8);

    let t = [(x, y), (x, y)];
    let r = &t[1].1;
    assert!(*r == y);
    let tv = unsafe { *(&raw const t[1]) };
    assert!(tv.0 == x && tv.1 == y);

    let o = [Some(x), None, Some(x)];
    let ro = &o[2];
    assert!(*ro == Some(x));
    let ov = unsafe { *(&raw const o[1]) };
    assert!(ov.is_none());

    let big = esbmc::any_u128();
    let wide = [Wide { flag: true, value: big, tail: x }, Wide { flag: false, value: big, tail: x }];
    let wv = unsafe { *(&raw const wide[1]) };
    assert!(wv.value == big && !wv.flag && wv.tail == x);
    let rv = &wide[1].value;
    assert!(*rv == big);
}
