use std::cell::Cell;

trait Value {
    fn get(&self) -> u8;
}
struct D<'a>(&'a Cell<u8>, u8);
impl Value for D<'_> {
    fn get(&self) -> u8 {
        self.1
    }
}
impl Drop for D<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}
struct W<T: ?Sized> {
    head: Option<Box<u8>>,
    tail: T,
}

fn main() {
    let log = Cell::new(0);
    let x = esbmc::any_u8();
    let w: Box<W<dyn Value + '_>> = Box::new(W { head: Some(Box::new(3)), tail: D(&log, x) });
    assert!(w.tail.get() == x && w.head.is_some() && log.get() == 0);
    drop(w);
    assert!(log.get() == 0);
}
