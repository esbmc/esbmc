fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let mut it = [a, b, 7].into_iter();
    it.next();
    it.next();
    // One element is left, not two.
    assert!(it.len() == 2);
}
