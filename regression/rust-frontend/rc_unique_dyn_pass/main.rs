#![feature(unique_rc_arc)]
use std::rc::{Rc, UniqueRc};

trait Shape {
    fn area(&self) -> u32;
}

struct Square(u16);

impl Shape for Square {
    fn area(&self) -> u32 {
        self.0 as u32 * self.0 as u32
    }
}

fn main() {
    let x = esbmc::any_u16();
    let u: UniqueRc<dyn Shape> = UniqueRc::new(Square(x));
    let a: Rc<dyn Shape> = UniqueRc::into_rc(u);
    assert!(a.area() == x as u32 * x as u32);
}
