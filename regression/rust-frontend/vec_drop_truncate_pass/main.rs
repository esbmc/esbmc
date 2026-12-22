use std::cell::Cell;

// Appends its digit to the trace when it is dropped.
struct Digit<'a>(&'a Cell<u32>, u32);

impl Drop for Digit<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 10 + self.1);
    }
}

fn main() {
    let trace = Cell::new(0);
    let mut v = vec![Digit(&trace, 1), Digit(&trace, 2), Digit(&trace, 3)];
    v.truncate(1);
    assert!(trace.get() == 23);
    v.clear();
    assert!(trace.get() == 231);
    assert!(v.is_empty());
}
