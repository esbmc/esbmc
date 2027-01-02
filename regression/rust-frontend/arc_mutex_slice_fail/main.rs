use std::sync::{Arc, Mutex};

fn main() {
    let v = esbmc::any_u8();
    let a: Arc<Mutex<[u8]>> = Arc::new(Mutex::new([1, 2, 3]));
    let b = Arc::clone(&a);
    a.lock().unwrap()[1] = v;
    let held = b.lock().unwrap();
    assert!(held.len() == 3 && held[0] == 1);
    assert!(held[1] == 2);
}
