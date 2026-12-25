trait Shape {
    fn area(&self) -> u32;
}
struct Square(u32);
impl Shape for Square {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
}

fn main() {
    let square = Square(3);
    let mut d: &dyn Shape = &square;
    unsafe { *(&raw mut d as *mut usize) = 0 };
    let _e = d;
}
