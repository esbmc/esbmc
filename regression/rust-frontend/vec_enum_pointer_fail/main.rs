enum E {
    A(Box<u8>),
    B(u32, u32),
}

fn main() {
    let x = esbmc::any_u32();
    let v = vec![E::A(Box::new(4)), E::B(2, x)];
    assert!(matches!(&v[0], E::A(b) if **b == 4));
    assert!(matches!(v[1], E::B(2, y) if y != 7));
}
