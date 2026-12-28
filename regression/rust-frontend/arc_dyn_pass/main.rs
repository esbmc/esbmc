use std::sync::Arc;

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
    let s: Arc<dyn Shape> = if esbmc::any_bool() {
        Arc::new(Square(n))
    } else {
        Arc::new(Rect { w: 3, h: n })
    };
    let t = Arc::clone(&s);
    assert!(Arc::strong_count(&s) == 2);
    drop(s);
    assert!(Arc::strong_count(&t) == 1);
    assert!(t.area() == n * n || t.area() == 3 * n);
}
