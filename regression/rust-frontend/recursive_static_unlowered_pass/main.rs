// `LOG` has no lowering and is not used: it must leave no trace in the type
// table that `Node` then shares.
struct Entry {
    next: *const Entry,
    text: Option<&'static dyn std::fmt::Pointer>,
}
#[allow(dead_code)]
static mut LOG: Entry = Entry { next: std::ptr::null(), text: None };

struct Node {
    value: u8,
    next: Option<Box<Node>>,
}

fn main() {
    let x = esbmc::any_u8();
    let node = Node { value: 1, next: Some(Box::new(Node { value: x, next: None })) };
    assert!(node.value == 1 && node.next.unwrap().value == x);
}
