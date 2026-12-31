use std::sync::Arc;

trait Shape {
    fn area(&self) -> u8;
}
struct Square(u8);
struct Rect(u8, u8);
impl Shape for Square {
    fn area(&self) -> u8 {
        self.0 * self.0
    }
}
impl Shape for Rect {
    fn area(&self) -> u8 {
        self.0 * self.1
    }
}

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 10);
    let s: Arc<dyn Shape> = if n < 5 {
        Arc::new(Square(n))
    } else {
        Arc::new(Rect(n, 2))
    };
    let w = Arc::downgrade(&s);
    assert!(w.upgrade().unwrap().area() != 18);
}
