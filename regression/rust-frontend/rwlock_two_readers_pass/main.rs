use std::sync::RwLock;

fn main() {
    let x = esbmc::any_u8();
    let l = RwLock::new(x);
    let a = l.read().unwrap();
    let b = l.read().unwrap();
    assert!(*a == x && *b == x);
    drop(a);
    drop(b);
    *l.write().unwrap() = 7;
    assert!(*l.read().unwrap() == 7);
}
