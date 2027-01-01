use std::num::Wrapping;
use std::ops::{Bound, ControlFlow};

struct W(u8);
struct Pair(u8, u32);
struct Empty();
struct Generic<T>(T, bool);

enum E {
    A(u8),
    B(u8),
    C { x: u8 },
    D(u32, u8),
}

struct Maker {
    make: fn(u8) -> E,
}

fn apply(f: fn(u8) -> E, x: u8) -> E {
    f(x)
}

fn maker() -> fn(u8, u32) -> Pair {
    Pair
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u32();
    let w: fn(u8) -> W = W;
    assert!(w(x).0 == x);
    let p = maker()(x, y);
    assert!(p.0 == x && p.1 == y);
    let empty: fn() -> Empty = Empty;
    let Empty() = empty();
    let g: fn(i16, bool) -> Generic<i16> = Generic;
    let g = g(-3, x == 1);
    assert!(g.0 == -3 && g.1 == (x == 1));

    assert!(matches!(apply(E::A, x), E::A(v) if v == x));
    assert!(matches!(apply(E::B, x), E::B(v) if v == x));
    assert!(matches!(apply(|x| E::C { x }, x), E::C { x: v } if v == x));
    let m = Maker { make: E::B };
    assert!(matches!((m.make)(x), E::B(v) if v == x));
    let d: fn(u32, u8) -> E = E::D;
    assert!(matches!(d(y, x), E::D(a, b) if a == y && b == x));

    let some: fn(u8) -> Option<u8> = Some;
    assert!(some(x) == Some(x));
    let err: fn(u8) -> Result<u32, u8> = Err;
    assert!(err(x) == Err(x));
    let wrapping: fn(u8) -> Wrapping<u8> = Wrapping;
    assert!(Some(x).map(wrapping).unwrap().0 == x);
    let bound: fn(u8) -> Bound<u8> = Bound::Excluded;
    assert!(matches!(bound(x), Bound::Excluded(v) if v == x));
    let flow: fn(u8) -> ControlFlow<u32, u8> = ControlFlow::Continue;
    assert!(matches!(flow(x), ControlFlow::Continue(v) if v == x));
}
