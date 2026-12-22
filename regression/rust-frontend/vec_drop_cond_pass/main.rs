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
    let more = esbmc::any_bool();
    {
        let mut v = Vec::with_capacity(2);
        v.push(Digit(&trace, 1));
        if more {
            v.push(Digit(&trace, 2));
        }
    }
    assert!(trace.get() == if more { 12 } else { 1 });
}
