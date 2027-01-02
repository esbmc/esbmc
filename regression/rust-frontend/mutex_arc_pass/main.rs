use std::sync::{Arc, Mutex};

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(Mutex::new(x));
    let b = Arc::clone(&a);
    *a.lock().unwrap() = x.wrapping_add(1);
    assert!(*b.lock().unwrap() == x.wrapping_add(1));
    drop(b);
    assert!(Arc::strong_count(&a) == 1);
}
