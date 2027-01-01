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
    let null: *const dyn Shape = std::ptr::null::<Square>();
    unsafe { *(&raw mut d as *mut *const dyn Shape) = null };
    let _e = d;
}
