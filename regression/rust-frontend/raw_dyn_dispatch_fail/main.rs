trait Shape {
    fn area(&self) -> u32;
}

struct Sq(u32);
struct Rect(u32, u32);

impl Shape for Sq {
    fn area(&self) -> u32 {
        self.0 * self.0
    }
}

impl Shape for Rect {
    fn area(&self) -> u32 {
        self.0 * self.1
    }
}

fn main() {
    let rect = Rect(3, 4);
    let p = &rect as *const Rect as *const dyn Shape;
    // Rect::area is 12; the Sq impl would give 9.
    assert!(unsafe { (*p).area() } == 9);
}
