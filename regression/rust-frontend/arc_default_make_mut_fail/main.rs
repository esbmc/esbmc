use std::sync::Arc;

fn main() {
    let mut a: Arc<[u64]> = Arc::default();
    Arc::make_mut(&mut a);
    assert!(Arc::strong_count(&a) == 2);
}
