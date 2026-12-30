use std::sync::{Arc, Weak};

struct Node {
    value: u8,
    me: Weak<Node>,
}

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new_cyclic(|me| {
        assert!(me.upgrade().is_none());
        Node {
            value: x,
            me: me.clone(),
        }
    });
    let b = a.me.upgrade().unwrap();
    assert!(b.value == x && Arc::strong_count(&a) == 2);
}
