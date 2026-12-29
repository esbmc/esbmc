// `Outer`'s destructor sees the field as it was: the field is dropped after.
use std::cell::Cell;

trait T {}

struct Inner<'a>(&'a Cell<u8>);
struct Outer<'a> {
    seen: &'a Cell<u8>,
    _inner: Inner<'a>,
}

impl T for Outer<'_> {}
impl Drop for Inner<'_> {
    fn drop(&mut self) {
        self.0.set(1);
    }
}
impl Drop for Outer<'_> {
    fn drop(&mut self) {
        assert!(self.seen.get() == 1, "inner first");
    }
}

fn main() {
    let seen = Cell::new(0);
    let _b: Box<dyn T + '_> = Box::new(Outer {
        seen: &seen,
        _inner: Inner(&seen),
    });
}
