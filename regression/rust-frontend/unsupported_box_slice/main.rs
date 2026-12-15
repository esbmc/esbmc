fn main() {
    let b: Box<[u8]> = Box::new([1u8, 2]);
    assert!(b.len() == 2);
}
