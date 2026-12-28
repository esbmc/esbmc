use std::collections::HashMap;

struct Node {
    value: u8,
    children: HashMap<u8, Node>,
}
fn main() {
    let leaf = Node {
        value: 3,
        children: HashMap::new(),
    };
    let mut root = Node {
        value: 1,
        children: HashMap::new(),
    };
    root.children.insert(7, leaf);
    assert!(root.children[&7].value == 3);
    let taken = std::mem::take(&mut root.children);
    assert!(root.children.is_empty() && taken.len() == 1);
    assert!(root.value == 1);
}
