fn main() {
    let a = [1u32, 2];
    let p = a.as_ptr();
    let q = p.wrapping_add((1usize << 62) + 1);
    assert!(unsafe { q.offset_from_unsigned(p) } != 1);
}
