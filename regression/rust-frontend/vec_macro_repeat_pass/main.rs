fn main() {
    let a = vec![7u8; 3];
    assert!(a.len() == 3);
    assert!(a[0] == 7 && a[1] == 7 && a[2] == 7);
    let b = vec![0u32; 4];
    assert!(b.len() == 4);
    assert!(b[0] == 0 && b[3] == 0);
    let d = vec![-3i8; 2];
    assert!(d[1] == -3);
    let e = vec![5u64; 0];
    assert!(e.is_empty());
    let n = esbmc::any_u8();
    let f = vec![n; 3];
    assert!(f[0] == n && f[2] == n);
}
