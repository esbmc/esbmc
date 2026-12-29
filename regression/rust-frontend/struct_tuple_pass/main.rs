struct Pair<T> {
    a: T,
    b: T,
}

struct Outer {
    inner: Pair<u8>,
    t: (i16, bool),
}

struct Tagged {
    unit: (),
    value: u8,
}

struct Holder<'a> {
    r: &'a mut u8,
}

fn make(v: u8) -> Outer {
    Outer { inner: Pair { a: v, b: v + 1 }, t: (-1, true) }
}

fn swap(p: (u8, u16)) -> (u16, u8) {
    (p.1, p.0)
}

fn main() {
    let v = esbmc::any_u8();
    esbmc::assume(v < 100);
    let mut o = make(v);
    o.inner.b += 1;
    o.t.0 -= 1;
    assert!(o.inner.a == v && o.inner.b == v + 2);
    assert!(o.t.0 == -2 && o.t.1);

    let mut x = 5u8;
    let h = Holder { r: &mut x };
    *h.r = 7;
    assert!(x == 7);

    let p: Pair<i64> = Pair { a: -3, b: 4 };
    assert!(p.a + p.b == 1);

    let s = swap((v, 300));
    let copy = s;
    assert!(copy.0 == 300 && copy.1 == v);

    let mut w = (Tagged { unit: (), value: 0 }, 1u8);
    w.0.value = esbmc::any_u8();
    let r = &mut w;
    let label = match r.0.value {
        0 => 1u8,
        _ => 2,
    };
    let _ = w.0.unit;
    assert!((label == 1) == (w.0.value == 0) && w.1 == 1);
}
