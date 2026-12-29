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
    let sq = Sq(3);
    let rect = Rect(3, 2);
    let pick = esbmc::any_bool();
    let p: *const dyn Shape = if pick { &sq as *const Sq } else { &rect as *const Rect };
    // 9 for the square, 6 for the rectangle.
    assert!(unsafe { p.as_ref().unwrap().area() } == 9);
}
