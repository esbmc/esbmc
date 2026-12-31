// The value moves into the box: it is dropped once, with the box.
use std::cell::Cell;

struct Count<'a>(&'a Cell<u8>);

impl Drop for Count<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let drops = Cell::new(0);
    let b = Some(Count(&drops)).map(Box::new);
    assert!(drops.get() == 0);
    drop(b);
    assert!(drops.get() == 1);
}
