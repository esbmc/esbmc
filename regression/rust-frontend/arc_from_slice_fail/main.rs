use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let s = [x, 7, 9];
    let a: Arc<[u32]> = Arc::from(&s[..]);
    let b = a.clone();
    assert!(Arc::strong_count(&a) == 2);
    drop(a);
    assert!(b.len() == 3 && b[1] == 7 && b[2] == 9);
    assert!(b[0] != x);
}
