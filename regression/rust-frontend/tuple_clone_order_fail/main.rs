use std::cell::Cell;

struct Trace<'a>(&'a Cell<u32>, u32);

impl Clone for Trace<'_> {
    fn clone(&self) -> Self {
        self.0.set(self.0.get() * 10 + self.1);
        Trace(self.0, self.1)
    }
}

fn main() {
    let log = Cell::new(0);
    let t = (Trace(&log, 1), Trace(&log, 2));
    let _c = t.clone();
    assert!(log.get() == 21);
}
