// `from_raw` takes over the count that `into_raw` left.
use std::sync::{Arc, Weak};

fn main() {
    let a: Arc<[u16]> = Arc::from([esbmc::any_u16()].as_slice());
    let w = unsafe { Weak::from_raw(Weak::into_raw(Arc::downgrade(&a))) };
    drop(w);
    assert!(Arc::weak_count(&a) == 1);
}
