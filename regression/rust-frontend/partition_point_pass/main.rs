fn main() {
    let a: [u8; 5] = [1, 2, 4, 8, 16];
    let k = esbmc::any_u8();
    let i = a.partition_point(|&e| e < k);
    assert!(i <= 5);
    assert!(i == 0 || a[i - 1] < k);
    assert!(i == 5 || a[i] >= k);
}
