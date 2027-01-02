fn main() {
    let b = Box::new(1u8);
    let old = &raw const *b;
    drop(b);
    // A new allocation may reuse the address of the freed one.
    let c = Box::new(1u8);
    assert!(vec![old] != vec![&raw const *c]);
}
