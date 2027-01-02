fn main() {
    let (a, b) = (1u8, 1u8);
    let mut pointers = vec![&raw const a, &raw const b, &raw const b];
    pointers.dedup();
    assert!(pointers.len() == 2);
}
