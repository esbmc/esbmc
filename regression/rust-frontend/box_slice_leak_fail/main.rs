fn main() {
    let b: Box<[u8]> = Box::new([1u8, 2, 3]);
    assert!(b.len() == 3);
    std::mem::forget(b);
}
