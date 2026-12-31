use std::sync::Arc;

fn main() {
    let x = esbmc::any_i64();
    let mut a: Arc<[i64]> = Arc::from(&[1i64, 2][..]);
    let b = a.clone();
    Arc::make_mut(&mut a)[1] = x;
    assert!(a[0] == 1 && a[1] == x);
    assert!(b[1] == 2);
}
