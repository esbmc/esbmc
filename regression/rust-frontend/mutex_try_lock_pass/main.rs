use std::sync::Mutex;

fn main() {
    let m = Mutex::new(esbmc::any_u8());
    assert!(m.try_lock().is_ok());
    let g = m.lock().unwrap();
    assert!(m.try_lock().is_err());
    assert!(!m.is_poisoned());
    drop(g);
    assert!(m.try_lock().is_ok());
}
