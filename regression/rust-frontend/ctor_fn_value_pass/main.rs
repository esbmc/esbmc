use std::num::Wrapping;

struct Local(u8);

enum E {
    A(u8),
    B(u8),
    C(u8, u8),
}

fn apply<F: Fn(u8) -> E>(f: F, x: u8) -> E {
    f(x)
}

fn apply_mut<F: FnMut(u8, u8) -> E>(mut f: F, x: u8, y: u8) -> E {
    f(x, y)
}

fn apply_once<F: FnOnce(u16) -> Wrapping<u16>>(f: F, x: u16) -> Wrapping<u16> {
    f(x)
}

fn main() {
    let x = esbmc::any_u8();
    let l = Some(x).map(Local).unwrap();
    assert!(l.0 == x);
    let w = Some(x).map(Wrapping).unwrap();
    assert!(w.0 == x);
    match Some(x).map(Some).unwrap() {
        Some(y) => assert!(y == x),
        None => assert!(false),
    }
    let r: Result<u8, u8> = Some(x).map(Err).unwrap();
    match r {
        Err(y) => assert!(y == x),
        Ok(_) => assert!(false),
    }
    match apply(E::B, x) {
        E::B(y) => assert!(y == x),
        _ => assert!(false),
    }
    match apply(E::A, x) {
        E::A(y) => assert!(y == x),
        _ => assert!(false),
    }
    let y = esbmc::any_u8();
    match apply_mut(E::C, x, y) {
        E::C(a, b) => assert!(a == x && b == y),
        _ => assert!(false),
    }
    let z = esbmc::any_u16();
    assert!(apply_once(Wrapping, z).0 == z);
}
