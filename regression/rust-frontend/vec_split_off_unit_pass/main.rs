use std::sync::atomic::{AtomicU32, Ordering};

static DROPS: AtomicU32 = AtomicU32::new(0);

struct Empty;

impl Drop for Empty {
    fn drop(&mut self) {
        DROPS.fetch_add(1, Ordering::SeqCst);
    }
}

fn main() {
    let mut v = Vec::new();
    v.push(());
    v.push(());
    v.push(());
    let tail = v.split_off(1);
    assert!(v.len() == 1 && tail.len() == 2);

    let mut e = Vec::new();
    e.push(Empty);
    e.push(Empty);
    drop(e.split_off(1));
    assert!(e.len() == 1 && DROPS.load(Ordering::SeqCst) == 1);
}
