use std::cell::Cell;
use std::sync::Arc;

struct Counter<'a>(&'a Cell<u8>);

impl Drop for Counter<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let drops = Cell::new(0);
    let a = Arc::new(Counter(&drops));
    let b = Arc::clone(&a);
    drop(a);
    assert!(drops.get() == 0);
    drop(b);
    assert!(drops.get() == 1);
}
