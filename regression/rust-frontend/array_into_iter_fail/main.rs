fn main() {
    let a = esbmc::any_u8();
    let b = esbmc::any_u8();
    let c = esbmc::any_u8();
    let mut it = [a, b, c].into_iter();
    assert!(it.next() == Some(a));
    // The last element is c, not a.
    assert!(it.next_back() == Some(a));
}
