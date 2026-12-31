fn main() {
    let x = esbmc::any_u8();
    let b: Box<u8> = Some(x).map(Box::from).unwrap();
    assert!(*b == x);
}
