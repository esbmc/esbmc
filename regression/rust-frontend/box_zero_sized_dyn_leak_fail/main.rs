trait Shape {
    fn sides(&self) -> u32;
}

struct Circle;
struct Polygon(u32);

impl Shape for Circle {
    fn sides(&self) -> u32 {
        0
    }
}

impl Shape for Polygon {
    fn sides(&self) -> u32 {
        self.0
    }
}

fn shape(n: u32) -> Box<dyn Shape> {
    if n == 0 {
        Box::new(Circle)
    } else {
        Box::new(Polygon(n))
    }
}

fn main() {
    let n = esbmc::any_u32();
    // A `Circle` owns no memory; a `Polygon` does.
    std::mem::forget(shape(n));
}
