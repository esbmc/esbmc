fn main() {
    let b = Some(esbmc::any_u8()).map(Box::new).unwrap();
    assert!(*b == 7);
}
