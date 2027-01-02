fn main() {
    let a = [1u32, 2];
    let p = a.as_ptr();
    let q = p.wrapping_add((1usize << 62) + 1);
    assert!(q as usize - p as usize != 4);
}
