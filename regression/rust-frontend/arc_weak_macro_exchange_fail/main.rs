use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

// The calls of one repetition have the same span, but only the exchange in
// `downgrade` cannot fail spuriously.
macro_rules! each {
    ($(let $r:ident: $t:ty = $f:path, $($a:expr),*;)*) => { $(let $r: $t = $f($($a),*);)* };
}

fn main() {
    let a = Arc::new(esbmc::any_u8());
    let x = AtomicUsize::new(3);
    each! {
        let w: Weak<u8> = Arc::downgrade, &a;
        let r: Result<usize, usize> =
            AtomicUsize::compare_exchange_weak, &x, 3, 4, Ordering::Acquire, Ordering::Relaxed;
    }
    assert!(w.upgrade().is_some());
    assert!(r.is_ok());
}
