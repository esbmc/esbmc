// The recursive pointee is a tuple, an array, a slice element, and a type
// reached through a fn pointer's parameter.
struct Pair(Option<Box<(u8, Pair)>>);
struct Quad {
    v: u8,
    kids: Option<Box<[Quad; 2]>>,
}
struct Tree<'a> {
    v: u8,
    kids: &'a [Tree<'a>],
}
struct Method {
    v: u8,
    get: fn(&Method) -> u8,
}

fn value(m: &Method) -> u8 {
    m.v
}

fn main() {
    let x = esbmc::any_u8();
    let pair = Pair(Some(Box::new((x, Pair(None)))));
    let p = pair.0.as_ref().unwrap();
    assert!(p.0 == x && p.1 .0.is_none());

    let kids = [Quad { v: x, kids: None }, Quad { v: 3, kids: None }];
    let quad = Quad { v: 1, kids: Some(Box::new(kids)) };
    let k = quad.kids.as_ref().unwrap();
    assert!(k[0].v == x && k[1].v == 3 && quad.v == 1);

    let leaves = [Tree { v: x, kids: &[] }, Tree { v: 2, kids: &[] }];
    let tree = Tree { v: 1, kids: &leaves };
    let mut sum = tree.v as u32;
    let mut i = 0;
    while i < tree.kids.len() {
        sum += tree.kids[i].v as u32;
        i += 1;
    }
    assert!(sum == x as u32 + 3 && tree.kids[1].kids.is_empty());

    let method = Method { v: x, get: value };
    assert!((method.get)(&method) == x);
}
