enum E {
    A(u8),
    B(u8),
}

fn main() {
    let e = if esbmc::any_bool() { E::A(1) } else { E::B(1) };
    let p = match e {
        E::A(x) | E::B(x) => &raw const x,
    };
    assert!(unsafe { *p } == 1);
}
