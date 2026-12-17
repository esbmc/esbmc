// Dropping a value frees every box it owns, through enums, structs, tuples,
// arrays and nested boxes, so no object leaks.
struct Pair {
    a: Box<u8>,
    b: Option<Box<u32>>,
}

enum Shape {
    Empty,
    One(Box<u8>),
    Two { x: Box<u8>, y: Box<Box<u16>> },
}

fn make(c: u8) -> Shape {
    match c % 3 {
        0 => Shape::Empty,
        1 => Shape::One(Box::new(c)),
        _ => Shape::Two {
            x: Box::new(c),
            y: Box::new(Box::new(c as u16)),
        },
    }
}

fn total(s: &Shape) -> u32 {
    match s {
        Shape::Empty => 0,
        Shape::One(b) => **b as u32,
        Shape::Two { x, y } => **x as u32 + ***y as u32,
    }
}

fn main() {
    let c = esbmc::any_u8();
    let o: Option<Box<u32>> = if c < 128 { Some(Box::new(c as u32)) } else { None };
    assert!(o.is_some() == (c < 128));
    let nested = Box::new(Box::new(c));
    assert!(**nested == c);
    let p = Pair {
        a: Box::new(1),
        b: Some(Box::new(2)),
    };
    assert!(*p.a == 1);
    let s = make(c);
    assert!(total(&s) <= 2 * c as u32);
    let mut t = (Box::new(3u8), [Box::new(4u8), Box::new(5u8)]);
    // Assigning over a value drops the old one.
    t.1[0] = Box::new(6);
    assert!(*t.0 + *t.1[0] + *t.1[1] == 14);
    // Moving a field out drops only the rest.
    let a = p.a;
    assert!(*a == 1);
    let mut k = 0u8;
    while k < 2 {
        let _q = Some(Box::new(Box::new(k)));
        k += 1;
    }
    drop(s);
}
