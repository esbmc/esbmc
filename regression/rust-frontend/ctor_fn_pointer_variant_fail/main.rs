enum E {
    A(u8),
    B(u8),
}

fn main() {
    let x = esbmc::any_u8();
    let f: fn(u8) -> E = E::B;
    match f(x) {
        E::A(_) => {}
        E::B(y) => assert!(y != x),
    }
}
