fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 100);
    let mut b: Box<[u8]> = (0..3u8).map(|i| i + n).collect();
    for x in &mut b {
        *x += 1;
    }
    let mut sum = 0u16;
    for x in &b {
        sum += u16::from(*x);
    }
    assert!(sum == 3 * u16::from(n) + 6);
}
