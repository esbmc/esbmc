enum E {
    A(u8),
    B(u8),
}

fn main() {
    let c = esbmc::any_bool();
    let x = esbmc::any_u8();
    let e = if c { E::A(x) } else { E::B(x) };
    match e {
        E::A(v) => assert!(v != 7),
        E::B(_) => {}
    }
}
