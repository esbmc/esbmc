struct Node {
    value: u8,
    next: Option<Box<Node>>,
}

fn main() {
    let x = esbmc::any_u8();
    let tail = Box::new(Node { value: x, next: None });
    let head = Node { value: 1, next: Some(tail) };
    let next = head.next.as_ref().unwrap();
    assert!(next.next.is_none());
    assert!(next.value != 200);
}
