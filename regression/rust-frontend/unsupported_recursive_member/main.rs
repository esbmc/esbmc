struct Node {
    next: Option<Box<Node>>,
    text: Option<Box<dyn std::fmt::Pointer>>,
}

fn main() {
    let node = Node {
        next: None,
        text: None,
    };
    assert!(node.next.is_none() && node.text.is_none());
}
