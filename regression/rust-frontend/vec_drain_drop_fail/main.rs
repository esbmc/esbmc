use std::cell::Cell;

struct D<'a>(&'a Cell<u32>, u32);

impl Drop for D<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 10 + self.1);
    }
}

fn main() {
    let log = Cell::new(0);
    let mut v = vec![D(&log, 1), D(&log, 2), D(&log, 3)];
    for d in v.drain(1..).rev() {
        drop(d);
    }
    assert!(v.len() == 1);
    assert!(log.get() != 32);
}
