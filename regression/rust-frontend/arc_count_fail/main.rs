use std::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_u8());
    let _b = Arc::clone(&a);
    assert!(Arc::strong_count(&a) == 1);
}
