struct Node {
    _value: u8,
    next: Option<Box<Node>>,
}

fn main() {
    let mut head = Node { _value: 1, next: Some(Box::new(Node { _value: 2, next: None })) };
    std::mem::forget(head.next.take());
}
