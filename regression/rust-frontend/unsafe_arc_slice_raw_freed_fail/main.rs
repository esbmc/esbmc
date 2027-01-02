use std::sync::Arc;

fn main() {
    let a: Arc<str> = Arc::from("ab");
    let p = Arc::into_raw(a);
    unsafe {
        Arc::decrement_strong_count(p);
        drop(Arc::from_raw(p));
    }
}
