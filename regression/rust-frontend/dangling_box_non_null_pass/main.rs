use std::mem::ManuallyDrop;
use std::ptr::NonNull;

struct Node {
    next: Option<NonNull<Node>>,
    value: NonNull<u32>,
}

fn main() {
    let node = Node {
        next: None,
        value: NonNull::dangling(),
    };
    let b = ManuallyDrop::new(Box::new(node));
    let p = &raw const b as *const Box<Node>;
    // Only the box points at an allocation, not the pointers in its value.
    let c = unsafe { p.read() };
    let value = c.value;
    assert!(c.next.is_none() && !value.as_ptr().is_null());
}
