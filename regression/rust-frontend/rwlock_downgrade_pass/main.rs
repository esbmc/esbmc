use std::sync::{RwLock, RwLockWriteGuard};

fn main() {
    let x = esbmc::any_u8();
    let l = RwLock::new(0);
    let mut w = l.write().unwrap();
    *w = x;
    let r = RwLockWriteGuard::downgrade(w);
    assert!(*r == x);
    assert!(*l.read().unwrap() == x);
    assert!(l.try_write().is_err());
    drop(r);
    *l.write().unwrap() = 1;
}
