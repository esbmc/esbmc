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

// The address of a vtable, which is stored right before the value.
fn main() {
    let b: ThinBox<dyn Shape> = ThinBox::new_unsize(Rect(1, 2));
    let vtable = unsafe { *(&raw const *b as *const usize).wrapping_sub(1) };
    assert!(vtable < 1000);
}
