// The tag propagates as a constant, so the recursion ends without a bound.
enum Tree {
    Leaf(u8),
    Node(Box<Tree>, Box<Tree>, char),
    Nil,
}

fn sum(t: &Tree) -> u32 {
    match t {
        Tree::Leaf(n) => u32::from(*n),
        Tree::Node(a, b, _) => sum(a) + sum(b),
        Tree::Nil => 0,
    }
}

fn main() {
    let x = esbmc::any_u8();
    let mut t = Tree::Leaf(x);
    for i in 0..3 {
        t = Tree::Node(Box::new(Tree::Leaf(i)), Box::new(t), 'a');
    }
    if let Tree::Node(_, _, c) = &mut t {
        unsafe { *(c as *mut char) = 'b' };
    }
    assert!(sum(&t) == u32::from(x) + 3);
    assert!(matches!(t, Tree::Node(_, _, 'b')));
    let _ = Tree::Nil;
}
