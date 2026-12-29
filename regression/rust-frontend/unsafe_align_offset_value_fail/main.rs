fn main() {
    let x = 0u32;
    let p = &x as *const u32;
    assert!(p.align_offset(2) == 1);
}
