use std::sync::RwLock;

fn main() {
    let l = RwLock::new(Box::new(esbmc::any_u8() & 0x7f));
    **l.write().unwrap() += 1;
    assert!(**l.read().unwrap() >= 1);
}
