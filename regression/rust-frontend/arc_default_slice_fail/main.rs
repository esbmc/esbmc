use std::sync::Arc;

fn empty() -> Arc<[u32]> {
    Arc::default()
}

fn main() {
    let a = empty();
    let _b = empty();
    assert!(Arc::strong_count(&a) == 2);
}
