// `Holder`'s drop glue frees its inner box, then the outer box is freed:
// nothing leaks.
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
    let n = esbmc::any_u8();
    let b: Box<dyn Shape> = Box::new(Holder { inner: Box::new(n) });
    assert!(b.sides() == n);
}
