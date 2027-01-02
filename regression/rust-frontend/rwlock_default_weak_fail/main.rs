// The compare-exchange is the crate's own, called by `RwLock::default`, not the
// lock's: a weak one may fail spuriously.
use std::sync::atomic::{AtomicU8, Ordering::SeqCst};
use std::sync::RwLock;

struct T(u8);
impl Default for T {
    fn default() -> T {
        let a = AtomicU8::new(1);
        assert!(a.compare_exchange_weak(1, 2, SeqCst, SeqCst).is_ok());
        T(a.load(SeqCst))
    }
}

fn main() {
    let l: RwLock<T> = Default::default();
    assert!(l.read().unwrap().0 == 2);
}
