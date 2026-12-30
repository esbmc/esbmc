use std::sync::{Arc, Weak};

struct Node(Weak<Node>);

// The value does not exist yet when the closure runs.
fn main() {
    let a = Arc::new_cyclic(|me: &Weak<Node>| {
        assert!(me.upgrade().is_some());
        Node(me.clone())
    });
    drop(a);
}
