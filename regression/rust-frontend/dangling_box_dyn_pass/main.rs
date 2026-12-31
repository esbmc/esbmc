trait Shape {
    fn area(&self) -> u32;
}
struct Square(u32);
impl Shape for Square {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
}

fn duplicate(b: &Box<dyn Shape>) -> Box<dyn Shape> {
    unsafe { std::ptr::read(b) }
}

fn main() {
    let b: Box<dyn Shape> = Box::new(Square(3));
    let c = duplicate(&b);
    assert!(c.area() == 9);
    std::mem::forget(c);
    assert!(b.area() == 9);
}
