struct Node<'a> {
    value: u8,
    next: Option<&'a Node<'a>>,
}

fn main() {
    let x = esbmc::any_u8();
    let a = Node { value: x, next: None };
    let b = Node { value: 1, next: Some(&a) };
    let c = Node { value: 2, next: Some(&b) };
    assert!(c.next.unwrap().next.unwrap().value == x);
    assert!(b.value + c.value == 3);
}
