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
    let v = vec![Digit(&trace, 1), Digit(&trace, 2), Digit(&trace, 3)];
    let mut it = v.into_iter();
    let first = it.next().unwrap();
    assert!(first.1 == 1);
    drop(it);
    assert!(trace.get() == 23);
}
