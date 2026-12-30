use std::sync::{Arc, Weak};

struct Child(Weak<u8>);

fn main() {
    let x = esbmc::any_u8();
    let parent = Arc::new(x);
    let child = Arc::new(Child(Arc::downgrade(&parent)));
    assert!(*child.0.upgrade().unwrap() == x);
    drop(parent);
    assert!(child.0.upgrade().is_some());
}
