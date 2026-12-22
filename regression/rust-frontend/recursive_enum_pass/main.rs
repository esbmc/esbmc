enum List {
    Cons(i32, Box<List>),
    Nil,
}
use List::{Cons, Nil};

fn sum(list: &List) -> i32 {
    match list {
        Cons(value, rest) => value.wrapping_add(sum(rest)),
        Nil => 0,
    }
}

fn main() {
    let x = esbmc::any_i32();
    let list = Cons(x, Box::new(Cons(2, Box::new(Nil))));
    assert!(sum(&list) == x.wrapping_add(2));
}
