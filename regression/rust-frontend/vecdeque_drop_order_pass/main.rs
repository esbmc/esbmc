use std::cell::Cell;
use std::collections::VecDeque;

// Appends its digit to the trace when it is dropped.
struct Digit<'a>(&'a Cell<u32>, u32);

impl Drop for Digit<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 10 + self.1);
    }
}

fn main() {
    let trace = Cell::new(0);
    let mut v = VecDeque::with_capacity(2);
    v.push_back(Digit(&trace, 2));
    v.push_front(Digit(&trace, 1));
    v.push_back(Digit(&trace, 3));
    v.push_back(Digit(&trace, 4));
    drop(v.pop_back());
    assert!(trace.get() == 4);
    drop(v);
    assert!(trace.get() == 4123);
}
