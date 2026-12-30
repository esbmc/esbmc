use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let mut a = Arc::new(x);
    let weak = Arc::downgrade(&a);
    // Only a `Weak` is left: the value moves to a new allocation.
    *Arc::make_mut(&mut a) ^= 1;
    assert!(*a == x ^ 1);
    assert!(weak.upgrade().is_none());
}
