use std::sync::RwLock;

fn main() {
    let l = RwLock::new(esbmc::any_u8());
    assert!(*l.read().unwrap() == *l.read().unwrap());
}
