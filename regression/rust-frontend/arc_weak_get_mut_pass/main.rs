use std::sync::Arc;

// A `Weak` could observe the change, so `get_mut` refuses while one exists.
fn main() {
    let x = esbmc::any_u8();
    let mut a = Arc::new(x);
    let w = Arc::downgrade(&a);
    assert!(Arc::get_mut(&mut a).is_none());
    drop(w);
    *Arc::get_mut(&mut a).unwrap() = 7;
    let w = Arc::downgrade(&a);
    assert!(Arc::try_unwrap(a) == Ok(7));
    assert!(w.upgrade().is_none());
}
