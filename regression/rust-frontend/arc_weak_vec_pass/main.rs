use std::sync::{Arc, Weak};

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(x);
    let gone = Arc::new(x);
    let mut watchers: Vec<Weak<u8>> = Vec::new();
    watchers.push(Arc::downgrade(&a));
    watchers.push(Arc::downgrade(&gone));
    drop(gone);
    let mut live = 0;
    for w in &watchers {
        if let Some(v) = w.upgrade() {
            assert!(*v == x);
            live += 1;
        }
    }
    assert!(live == 1);
}
