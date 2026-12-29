fn main() {
    let x = 0u32;
    let p = &x as *const u32;
    let _ = p.align_offset(3);
}
