#![feature(thin_box)]
use std::boxed::ThinBox;

trait Shape {
    fn area(&self) -> u32;
}
struct Square(u8);
impl Shape for Square {
    fn area(&self) -> u32 {
        self.0 as u32 * self.0 as u32
    }
}
struct Rect(u8, u32);
impl Shape for Rect {
    fn area(&self) -> u32 {
        self.0 as u32 * (self.1 & 0xff)
    }
}

fn main() {
    let x = esbmc::any_u8();
    let y = esbmc::any_u32();
    let square: ThinBox<dyn Shape> = ThinBox::new_unsize(Square(x));
    let rect: ThinBox<dyn Shape> = ThinBox::new_unsize(Rect(x, y));
    assert!(square.area() == x as u32 * x as u32);
    assert!(rect.area() == x as u32 * (y & 0xff));
}
