use std::sync::mpsc::SendError;

enum E {
    A(u8, u8),
    B(u8, u8),
}

fn main() {
    let x = esbmc::any_u8();
    let y = 7;
    let b = E::B;
    match b(x, y) {
        E::A(..) => assert!(false),
        E::B(p, q) => assert!(p == x && q == y),
    }
    let a: Box<dyn Fn(u8, u8) -> E> = Box::new(E::A);
    assert!(matches!(a(x, y), E::A(p, q) if p == x && q == y));
    let some = Some;
    assert!(some(x) == Some(x));
    // A constructor of std.
    let error: fn(u8) -> SendError<u8> = SendError;
    assert!(error(x).0 == x);
}
