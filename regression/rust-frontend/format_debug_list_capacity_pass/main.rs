fn main() {
    // The pieces are `[`, `1`, `, `, ..: 8 bytes are filled one by one, then doubled.
    assert!(format!("{:?}", [1u8, 2]).capacity() == 8);
    let s = format!("{:?}", [1u8, 2, 3]);
    assert!(s.capacity() == 16);
}
