fn main() {
    let mut b: Box<[u8]> = Box::new([1u8, 2, 3]);
    b[1] = 9;
    assert!(b.len() == 3);
    assert!(b[0] == 1 && b[1] == 9 && b[2] == 3);
}
