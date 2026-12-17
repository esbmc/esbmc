trait Shape {
    fn area(&self) -> u32;
}

struct Sq(u32);

impl Shape for Sq {
    fn area(&self) -> u32 {
        self.0
    }
}

fn dangling() -> *const dyn Shape {
    let sq = Sq(3);
    &sq as *const Sq
}

fn main() {
    let p = dangling();
    assert!(unsafe { p.as_ref().unwrap().area() } == 3);
}
