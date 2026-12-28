fn main() {
    let a = [0u8; 8];
    assert!(a.as_ptr().align_offset(2) == 0);
}
