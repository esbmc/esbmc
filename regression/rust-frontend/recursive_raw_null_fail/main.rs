struct Node {
    value: u8,
    next: *const Node,
}

fn main() {
    let a = Node { value: 1, next: std::ptr::null() };
    let value = unsafe { (*a.next).value };
    assert!(value == a.value);
}
