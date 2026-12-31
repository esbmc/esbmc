use std::sync::Mutex;

fn main() {
    let m = Mutex::new(esbmc::any_u8());
    std::mem::forget(m.lock().unwrap());
    // The guard never unlocks it.
    assert!(m.try_lock().is_err());
    let moved = m;
    assert!(moved.try_lock().is_err());
}
