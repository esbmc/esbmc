struct Tree {
    value: u8,
    left: Option<Box<Tree>>,
    right: Option<Box<Tree>>,
}

fn insert(tree: &mut Option<Box<Tree>>, value: u8) {
    match tree {
        None => *tree = Some(Box::new(Tree { value, left: None, right: None })),
        Some(t) if value < t.value => insert(&mut t.left, value),
        Some(t) => insert(&mut t.right, value),
    }
}

fn main() {
    let x = esbmc::any_u8();
    let mut tree = None;
    insert(&mut tree, 5);
    insert(&mut tree, x);
    let root = tree.unwrap();
    assert!(root.left.is_none() || root.right.is_none());
    assert!(root.right.is_some());
}
