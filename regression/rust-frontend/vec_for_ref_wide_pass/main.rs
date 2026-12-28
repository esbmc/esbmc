// Elements wider than a byte: the iterator steps by whole elements.
fn main() {
    let a = esbmc::any_u8() as u32;
    let v = vec![a << 16, 0x0102_0304, 7];
    let mut sum = 0u32;
    for x in v.iter() {
        sum += *x;
    }
    assert!(sum == (a << 16) + 0x0102_0304 + 7);
}
