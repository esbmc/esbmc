use std::sync::Arc;

fn main() {
    let a: Arc<[u8]> = Arc::default();
    let a: Arc<[u8; 0]> = a.try_into().unwrap();
    let p = Arc::into_raw(a);
    unsafe {
        Arc::increment_strong_count(p);
        Arc::decrement_strong_count(p);
        assert!(Arc::strong_count(&Arc::from_raw(p)) == 2);
    }
}
