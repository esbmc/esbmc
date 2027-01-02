use std::sync::{Arc, Weak};

trait Shape {
    fn area(&self) -> u8;
}
struct Square(u8);
struct Rect {
    w: u32,
    h: u8,
}
impl Shape for Square {
    fn area(&self) -> u8 {
        self.0 * self.0
    }
}
impl Shape for Rect {
    fn area(&self) -> u8 {
        self.w as u8 * self.h
    }
}

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 10);
    let empty: Weak<dyn Shape> = Weak::<Rect>::new();
    assert!(empty.upgrade().is_none());
    let s: Arc<dyn Shape> = Arc::new(Square(n));
    let w = Arc::downgrade(&s);
    assert!(Arc::weak_count(&s) == 1);
    assert!(w.upgrade().unwrap().area() == n * n);
    drop(s);
    assert!(w.upgrade().is_none());
}
