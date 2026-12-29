use std::cell::Cell;

struct Trace<'a>(&'a Cell<u32>, u32);

impl Clone for Trace<'_> {
    fn clone(&self) -> Self {
        self.0.set(self.0.get() * 10 + self.1);
        Trace(self.0, self.1 + 3)
    }
}

fn main() {
    let log = Cell::new(0);
    let t = (Trace(&log, 1), esbmc::any_u8(), (Trace(&log, 2), Trace(&log, 3)));
    let c = t.clone();
    assert!(log.get() == 123);
    assert!(c.0 .1 == 4 && c.1 == t.1 && c.2 .0 .1 == 5 && c.2 .1 .1 == 6);
}
