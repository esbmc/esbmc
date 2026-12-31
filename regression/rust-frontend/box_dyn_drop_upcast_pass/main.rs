// An upcast box drops the concrete type it was made from.
use std::cell::Cell;

trait Base {
    fn f(&self) -> u8;
}
trait Sub: Base {}

struct A<'a>(&'a Cell<u8>, u8);

impl Base for A<'_> {
    fn f(&self) -> u8 {
        self.1
    }
}
impl Sub for A<'_> {}
impl Drop for A<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

fn main() {
    let last = Cell::new(0);
    let v = esbmc::any_u8();
    {
        let s: Box<dyn Sub + '_> = Box::new(A(&last, v));
        let b: Box<dyn Base + '_> = s;
        assert!(b.f() == v);
        assert!(last.get() == 0);
    }
    assert!(last.get() == v);
}
