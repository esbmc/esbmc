fn main() {
    let a = [0u8; 3];
    let b = [0u8; 3];
    assert!(a.as_ptr().align_offset(2) == 0 && b.as_ptr().align_offset(2) == 0);
}
