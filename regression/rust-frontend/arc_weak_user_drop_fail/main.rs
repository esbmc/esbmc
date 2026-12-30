use std::cell::Cell;
use std::sync::Arc;

struct Guard<'a>(&'a Cell<u8>);
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let drops = Cell::new(0);
    let a = Arc::new(Guard(&drops));
    let w = Arc::downgrade(&a);
    drop(a);
    assert!(w.upgrade().is_some() || drops.get() == 0);
}
