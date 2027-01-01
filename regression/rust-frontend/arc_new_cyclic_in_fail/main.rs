#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::{Arc, Weak};

struct Node {
    value: u32,
    me: Weak<Node>,
}

fn main() {
    let x = esbmc::any_u32();
    let n = Arc::new_cyclic_in(|w| Node { value: x, me: w.clone() }, Global);
    assert!(n.me.upgrade().unwrap().value != x);
}
