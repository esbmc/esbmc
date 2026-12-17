fn main() {
    let mut b: Box<[u8]> = Box::new([1u8, 2, 3]);
    b[1] = 9;
    assert!(b[0] == 1);
    assert!(b[1] == 2);
}
