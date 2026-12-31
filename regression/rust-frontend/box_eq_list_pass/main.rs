#[derive(PartialEq)]
enum List {
    Nil,
    Cons(u8, Box<List>),
}
use List::*;
fn main() {
    let (x, y) = (esbmc::any_u8(), esbmc::any_u8());
    let a = Cons(1, Box::new(Cons(x, Box::new(Nil))));
    let b = Cons(1, Box::new(Cons(y, Box::new(Nil))));
    assert!((a == b) == (x == y));
    assert!(a != Cons(1, Box::new(Nil)));
}
