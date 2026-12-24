fn main() {
    let a = vec![esbmc::any_u8(), 2];
    let mut b = vec![7u8, 8, 9];
    b.clone_from(&a);
    assert!(b[0] == a[0] && b[1] == 2);
    assert!(b.len() == 3);
}
