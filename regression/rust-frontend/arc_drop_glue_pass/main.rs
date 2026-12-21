use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(Box::new(x));
    let b = Arc::clone(&a);
    assert!(**b == x);
    drop(a);
    assert!(Arc::strong_count(&b) == 1);
}
