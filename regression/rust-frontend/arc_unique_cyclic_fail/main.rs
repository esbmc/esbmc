#![feature(unique_rc_arc)]
use std::sync::{Arc, UniqueArc, Weak};

struct Node {
    value: u32,
    me: Weak<Node>,
}

fn main() {
    let x = esbmc::any_u32();
    let mut u = UniqueArc::new(Node { value: x, me: Weak::new() });
    u.me = UniqueArc::downgrade(&u);
    let n: Arc<Node> = UniqueArc::into_arc(u);
    assert!(n.me.upgrade().unwrap().value != x);
}
