use std::sync::RwLock;

fn main() {
    let l = RwLock::new(esbmc::any_u8());
    let _r = l.read().unwrap();
    assert!(l.try_write().is_ok());
}
