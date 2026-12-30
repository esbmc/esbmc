use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let a: Arc<u32> = Arc::from(Box::new(x));
    let b = Arc::clone(&a);
    assert!(*b == x && Arc::strong_count(&a) == 2);
    // The value moves: its own allocation is freed once.
    let c: Arc<Box<u8>> = Arc::from(Box::new(Box::new(5)));
    assert!(**c == 5);
}
