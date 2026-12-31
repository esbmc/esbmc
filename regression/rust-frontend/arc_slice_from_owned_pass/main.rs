use std::sync::Arc;

fn main() {
    let x = esbmc::any_u16();
    let v: Arc<[u16]> = Arc::from(vec![x, 7]);
    let b: Arc<[u16]> = Arc::from(Box::<[u16]>::from([7, x]));
    let a: Arc<[u16]> = Arc::from([x, 7]);
    assert!(v.len() == 2 && b.len() == 2);
    assert!(v[0] == b[1] && v[1] == b[0]);
    assert!(a[0] == v[0]);
}
