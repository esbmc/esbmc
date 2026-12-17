trait Shape {
    fn area(&self) -> u32;
}

struct Sq(u32);

impl Shape for Sq {
    fn area(&self) -> u32 {
        self.0
    }
}

fn main() {
    let sq = Sq(3);
    let p = &sq as *const Sq as *const dyn Shape;
    // `as_ref` on a wide raw pointer is not lowered.
    assert!(unsafe { p.as_ref().unwrap().area() } == 3);
}
