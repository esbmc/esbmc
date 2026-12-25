fn main() {
    let a = esbmc::any_u8();
    let mut v = vec![a, 2];
    let mut n = 0u32;
    for x in v.drain(..) {
        n = n * 256 + x as u32;
    }
    assert!(n == a as u32 * 256 + 2);
    assert!(v.is_empty() && v.capacity() >= 2);
}
