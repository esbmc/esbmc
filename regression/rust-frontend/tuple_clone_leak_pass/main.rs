fn main() {
    let a = (Box::new(esbmc::any_u8()), 1u8);
    drop(a.clone());
    assert!(a.1 == 1);
}
