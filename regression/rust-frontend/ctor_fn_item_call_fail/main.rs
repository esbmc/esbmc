enum E {
    A(u8, u8),
    B(u8, u8),
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u8();
    let b = E::B;
    match b(x, y) {
        E::A(..) => {}
        E::B(p, q) => assert!(p <= q),
    }
}
