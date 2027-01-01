#![feature(unique_rc_arc)]
use std::sync::{Arc, UniqueArc};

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
    let u: UniqueArc<dyn Shape> = UniqueArc::new(Square(x));
    let a: Arc<dyn Shape> = UniqueArc::into_arc(u);
    assert!(a.area() == x as u32 * x as u32);
}
