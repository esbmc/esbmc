enum E {
    A(Box<u8>),
    B(u32, u32),
    C,
}

fn main() {
    let x = esbmc::any_u32();
    let mut v = Vec::new();
    v.push(E::C);
    v.push(E::B(2, x));
    v.push(E::A(Box::new(4)));
    assert!(matches!(v[0], E::C));
    assert!(matches!(v[1], E::B(2, y) if y == x));
    assert!(matches!(&v[2], E::A(b) if **b == 4));
}
