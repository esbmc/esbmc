use std::sync::Arc;

fn main() {
    let mut a = Arc::new(esbmc::any_u32());
    let weak = Arc::downgrade(&a);
    *Arc::make_mut(&mut a) = 1;
    assert!(weak.upgrade().is_some());
}
