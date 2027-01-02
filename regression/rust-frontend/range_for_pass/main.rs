fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n <= 6);
    let mut sum: u32 = 0;
    let mut count: u8 = 0;
    for i in 0..n {
        assert!(i == count);
        sum += i as u32;
        count += 1;
    }
    assert!(count == n);
    assert!(sum == n as u32 * (n as u32).saturating_sub(1) / 2);
}
