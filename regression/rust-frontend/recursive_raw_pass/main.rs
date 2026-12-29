struct Node {
    value: u8,
    next: *const Node,
}

fn main() {
    let x = esbmc::any_u8();
    let a = Node { value: x, next: std::ptr::null() };
    let b = Node { value: 1, next: &a };
    let value = unsafe { (*b.next).value };
    assert!(value == x && b.value == 1 && a.next.is_null());
    let nodes = [a, b];
    let second = unsafe { nodes.as_ptr().add(1).read() };
    assert!(second.value == 1);
}
