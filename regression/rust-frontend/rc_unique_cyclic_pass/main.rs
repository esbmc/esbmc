#![feature(unique_rc_arc)]
use std::rc::{Rc, UniqueRc, Weak};

struct Node {
    value: u32,
    me: Weak<Node>,
}

fn main() {
    let x = esbmc::any_u32();
    let mut u = UniqueRc::new(Node { value: x, me: Weak::new() });
    u.me = UniqueRc::downgrade(&u);
    let n: Rc<Node> = UniqueRc::into_rc(u);
    assert!(n.me.upgrade().unwrap().value == x);
}
