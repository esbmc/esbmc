struct Node {
    value: u8,
    next: Option<Box<Node>>,
}

fn main() {
    let x = esbmc::any_u8();
    let mut head = Node { value: 1, next: Some(Box::new(Node { value: 2, next: None })) };
    {
        let n = head.next.as_mut().unwrap();
        n.value = x;
        n.next = Some(Box::new(Node { value: 9, next: None }));
    }
    let tail = head.next.take().unwrap();
    assert!(head.next.is_none() && head.value == 1);
    assert!(tail.value == x && tail.next.as_ref().unwrap().value == 9);
    let mut other = Node { value: 3, next: None };
    std::mem::swap(&mut head, &mut other);
    assert!(head.value == 3 && other.value == 1);
    head = std::mem::replace(&mut other, *tail);
    assert!(head.value == 1 && other.value == x && other.next.unwrap().value == 9);
}
