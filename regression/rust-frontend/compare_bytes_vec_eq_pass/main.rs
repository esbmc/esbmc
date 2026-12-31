fn main() {
    let n = esbmc::any_u8();
    let x = vec![n, 2, 3];
    let y = vec![n, 2, 3];
    assert!(x == y);
    let z = vec![n, 2, 4];
    assert!(x != z);
    let w = vec![n, 2];
    assert!(x != w);
    assert_eq!(Vec::<u8>::new(), Vec::<u8>::new());
    assert!(x != Vec::<u8>::new());
}
