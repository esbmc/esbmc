use std::rc::Rc;

trait Shape {
    fn area(&self) -> u8;
}
struct Rect {
    w: u32,
    h: u8,
}
impl Shape for Rect {
    fn area(&self) -> u8 {
        self.w as u8 * self.h
    }
}

fn leak(h: u8) -> u8 {
    let s: Rc<dyn Shape> = Rc::new(Rect { w: 1, h });
    std::mem::forget(s.clone());
    s.area()
}

fn main() {
    assert!(leak(1) == 1 && leak(2) == 2 && leak(3) == 3);
}
