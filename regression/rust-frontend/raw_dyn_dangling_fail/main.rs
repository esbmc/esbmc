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
    let p: *const dyn Shape;
    {
        let sq = Sq(3);
        p = &sq as *const Sq;
    }
    let _ = unsafe { (*p).area() };
}
