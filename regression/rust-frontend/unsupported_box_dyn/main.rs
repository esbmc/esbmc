// Dropping the box would have to run `Holder`'s drop glue (free its inner
// box) through the vtable.
trait Shape {
    fn sides(&self) -> u8;
}

struct Holder {
    inner: Box<u8>,
}

impl Shape for Holder {
    fn sides(&self) -> u8 {
        *self.inner
    }
}

fn main() {
    let b: Box<dyn Shape> = Box::new(Holder { inner: Box::new(4) });
    assert!(b.sides() == 4);
}
