use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(Arc::new(x));
    let b = Arc::clone(&a);
    assert!(Arc::strong_count(&a) == 2);
    assert!(Arc::strong_count(&*a) == 1);
    assert!(**b == x);
}
