struct Tree<'a> {
    v: u8,
    kids: &'a [Tree<'a>],
}

fn main() {
    let x = esbmc::any_u8();
    let leaves = [Tree { v: x, kids: &[] }, Tree { v: 2, kids: &[] }];
    let tree = Tree { v: 1, kids: &leaves };
    let mut sum = tree.v as u32;
    for t in tree.kids {
        sum += t.v as u32;
    }
    assert!(sum == x as u32 + 1);
}
