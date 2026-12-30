use std::cell::Cell;

#[derive(Clone, Copy, PartialEq)]
enum Shape {
    Empty,
    Square(u32),
    Mixed(u8, u64),
}

thread_local! {
    static LOCAL: Cell<u32> = const { Cell::new(5) };
}

fn main() {
    let (a, b) = (Cell::new(String::from("ab")), Cell::new(String::from("c")));
    a.swap(&b);
    assert!(a.into_inner() == "c" && b.into_inner() == "ab");

    let (a, b) = (Box::new(Cell::new(1u16)), Box::new(Cell::new(2u16)));
    a.swap(&b);
    assert!(a.get() == 2 && b.get() == 1);

    let (mut x, mut y) = (3u64, 4u64);
    Cell::from_mut(&mut x).swap(Cell::from_mut(&mut y));
    assert!(x == 4 && y == 3);

    let (a, b) = (Cell::new(Shape::Mixed(1, 2)), Cell::new(Shape::Square(3)));
    a.swap(&b);
    assert!(a.get() == Shape::Square(3) && b.get() == Shape::Mixed(1, 2));
    b.swap(&Cell::new(Shape::Empty));
    assert!(b.get() == Shape::Empty);

    let a = Cell::new(6);
    LOCAL.with(|local| local.swap(&a));
    assert!(LOCAL.get() == 6 && a.get() == 5);
}
