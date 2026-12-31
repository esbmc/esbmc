use std::rc::Rc;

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
    let s: Rc<dyn Shape> = if esbmc::any_bool() {
        Rc::new(Square(n))
    } else {
        Rc::new(Rect { w: 3, h: n })
    };
    let t = Rc::clone(&s);
    assert!(Rc::strong_count(&s) == 2);
    drop(s);
    assert!(Rc::strong_count(&t) == 1);
    assert!(t.area() == n * n || t.area() == 3 * n);
}
