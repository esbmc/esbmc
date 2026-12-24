use std::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_u32());
    let b = Arc::clone(&a);
    drop(b);
    assert!(Arc::strong_count(&a) == 2);
}
