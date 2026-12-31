fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let mut v = vec![7u8];
    v.extend((0..2usize).map(|i| a[i] ^ 1));
    assert!(v.len() == 3 && v[0] == 7 && v[1] == a[0] ^ 1);
    assert!(v[2] == a[1] ^ 1);
}
