fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8()];
    let mut b = [0u8; 2];
    b.copy_from_slice(&a);
    assert!(b[1] != a[1]);
}
