struct Node {
    value: u8,
    next: Option<Box<Node>>,
}

fn main() {
    let x = esbmc::any_u8();
    let tail = Node { value: x, next: None };
    let head = Node { value: 1, next: Some(Box::new(Node { value: 2, next: Some(Box::new(tail)) })) };
    assert!(head.next.as_ref().unwrap().next.as_ref().unwrap().value == x);
    assert!(head.value == 1 && head.next.unwrap().value == 2);
}
