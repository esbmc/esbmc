fn main() {
    let x = esbmc::any_u8();
    let (a, b): (Box<[u8]>, Box<[u8]>) = (Box::new([x, 2]), Box::new([7, 2]));
    assert!(a != b);
}
