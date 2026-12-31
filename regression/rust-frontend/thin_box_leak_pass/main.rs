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
    let _a = ThinBox::new(esbmc::any_u32());
    let _b = ThinBox::<[u8]>::new_unsize([esbmc::any_u8(); 3]);
    let _c: ThinBox<dyn Shape> = ThinBox::new_unsize(Rect(1, 2));
    let _d: ThinBox<dyn Shape> = ThinBox::new_unsize(Square(1));
    let _e = ThinBox::<[u8]>::new_unsize([]);
}
