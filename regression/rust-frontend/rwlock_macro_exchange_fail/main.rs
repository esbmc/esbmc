use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::RwLock;

// The calls of one repetition have the same span, but only the exchange in
// `write` cannot fail spuriously.
macro_rules! each {
    ($(let $r:ident = $f:path, $($a:expr),*;)*) => { $(let $r = $f($($a),*);)* };
}

fn main() {
    let lock = RwLock::new(esbmc::any_u8());
    let x = AtomicU32::new(3);
    each! {
        let guard = RwLock::write, &lock;
        let r = AtomicU32::compare_exchange_weak, &x, 3, 4, Ordering::Acquire, Ordering::Relaxed;
    }
    drop(guard);
    assert!(r.is_ok());
}
