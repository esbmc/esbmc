fn main() {
    let b: Box<[u8]> = Box::from(&[1u8, 2][..]);
    assert!(b[0] == 1);
}
