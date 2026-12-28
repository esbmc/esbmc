struct Node {
    value: u8,
    next: Option<Box<Node>>,
}

// The number of nodes and the wrapping sum of their values.
fn walk(mut node: Option<&Node>) -> (u8, u8) {
    let (mut count, mut sum) = (0, 0u8);
    while let Some(n) = node {
        count += 1;
        sum = sum.wrapping_add(n.value);
        node = n.next.as_deref();
    }
    (count, sum)
}

fn main() {
    let x = esbmc::any_u8();
    let mut head = None;
    for value in [x, 1, 2] {
        head = Some(Box::new(Node { value, next: head }));
    }
    assert!(head.as_ref().unwrap().value == 2);
    assert!(walk(head.as_deref()) == (3, x.wrapping_add(3)));
    let rest = head.unwrap().next;
    assert!(walk(rest.as_deref()) == (2, x.wrapping_add(1)));
}
