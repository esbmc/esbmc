use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(x);
    let b = Arc::clone(&a);
    assert!(Arc::strong_count(&a) == 2);
    assert!(*a == x && *b == x);
    drop(b);
    assert!(Arc::strong_count(&a) == 1);
    let c = a.clone();
    let d = c.clone();
    assert!(Arc::strong_count(&a) == 3);
    assert!(Arc::ptr_eq(&a, &d));
}
