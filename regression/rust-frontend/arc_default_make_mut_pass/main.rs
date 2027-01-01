use std::pin::Pin;
use std::sync::Arc;

fn main() {
    let mut a: Arc<[u64]> = Arc::default();
    assert!(Arc::make_mut(&mut a).is_empty());
    assert!(Arc::strong_count(&a) == 1);
    let b: Pin<Arc<[u64]>> = Pin::default();
    assert!(b.is_empty());
    let c: Arc<[u64]> = Arc::default();
    assert!(Arc::strong_count(&c) == 3);
}
