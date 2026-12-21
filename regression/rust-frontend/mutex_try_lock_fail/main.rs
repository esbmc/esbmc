use std::sync::Mutex;

fn main() {
    let m = Mutex::new(esbmc::any_u8());
    let _g = m.lock().unwrap();
    assert!(m.try_lock().is_ok());
}
