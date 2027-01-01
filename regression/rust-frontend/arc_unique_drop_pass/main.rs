#![feature(unique_rc_arc)]
use std::cell::Cell;
use std::sync::UniqueArc;

struct Count<'a>(&'a Cell<u32>, Box<u32>);

impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + *self.1);
    }
}

fn main() {
    let n = Cell::new(0);
    let u = UniqueArc::new(Count(&n, Box::new(1)));
    let w = UniqueArc::downgrade(&u);
    drop(u);
    assert!(n.get() == 1 && w.upgrade().is_none());
    drop(UniqueArc::into_arc(UniqueArc::new(Count(&n, Box::new(2)))));
    assert!(n.get() == 3);
}
