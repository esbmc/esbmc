// The ranges of `copy_from_slice` meet in one object, or lie in two.
fn main() {
    let n = esbmc::any_u8();
    let mut a = [1u8, 2, 3, n];
    let (x, y) = a.split_at_mut(2);
    x.copy_from_slice(y);
    assert!(x[0] == 3 && x[1] == n);
    let mut v = vec![0u8; 4];
    v.copy_from_slice(&a);
    assert!(v[0] == 3 && v[3] == n);
}
