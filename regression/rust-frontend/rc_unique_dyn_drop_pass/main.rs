#![feature(unique_rc_arc)]
use std::cell::Cell;
use std::rc::UniqueRc;

trait Shape {
    fn area(&self) -> u32;
}

struct Counted<'a>(&'a Cell<u32>);

impl Shape for Counted<'_> {
    fn area(&self) -> u32 {
        self.0.get()
    }
}

impl Drop for Counted<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let n = Cell::new(esbmc::any_u8() as u32);
    let u: UniqueRc<dyn Shape> = UniqueRc::new(Counted(&n));
    let w = UniqueRc::downgrade(&u);
    let before = u.area();
    drop(u);
    assert!(w.upgrade().is_none() && n.get() == before + 1);
}
