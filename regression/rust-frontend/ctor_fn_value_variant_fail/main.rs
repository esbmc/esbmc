enum E {
    A(u8),
    B(u8),
}

fn main() {
    let x = esbmc::any_u8();
    match Some(x).map(E::B).unwrap() {
        E::A(_) => {}
        E::B(_) => assert!(false),
    }
}
