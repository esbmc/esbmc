use std::cell::Cell;

struct Guard<'a>(&'a Cell<u8>);

impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let count = Cell::new(esbmc::any_u8());
    esbmc::assume(count.get() < 100);
    let before = count.get();
    let make: fn(_) -> _ = Guard;
    drop(make(&count));
    // The one value is dropped once.
    assert!(count.get() != before + 1);
}
