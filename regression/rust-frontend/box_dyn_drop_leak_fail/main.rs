// The destructor allocates a box and forgets it: the leak exists only if the
// drop through the dyn value runs the destructor.
trait Shape {
    fn sides(&self) -> u8;
}

struct Leaky(u8);

impl Shape for Leaky {
    fn sides(&self) -> u8 {
        self.0
    }
}
impl Drop for Leaky {
    fn drop(&mut self) {
        std::mem::forget(Box::new(self.0));
    }
}

fn main() {
    let n = esbmc::any_u8();
    let b: Box<dyn Shape> = Box::new(Leaky(n));
    assert!(b.sides() == n);
}
