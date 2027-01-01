use std::sync::Arc;

fn main() {
    let a: Arc<[u8]> = Arc::default();
    let a: Arc<[u8; 0]> = a.try_into().unwrap();
    let p = Arc::into_raw(a);
    unsafe {
        Arc::decrement_strong_count(p);
        // Releases the count of alloc's own static.
        Arc::decrement_strong_count(p);
    }
}
