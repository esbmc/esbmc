fn main() {
    let b = Box::new(250u8);
    let x = esbmc::any_u8();
    let s = *b + x;
    assert!(s >= 250);
}
