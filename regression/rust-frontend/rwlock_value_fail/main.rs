use std::sync::RwLock;

fn main() {
    let x = esbmc::any_u8();
    let l = RwLock::new(x);
    *l.write().unwrap() = x.wrapping_add(1);
    assert!(*l.read().unwrap() == x);
}
