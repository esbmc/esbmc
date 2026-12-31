use std::cell::Cell;
use std::collections::HashMap;

struct D<'a>(u8, &'a Cell<u8>);
impl Drop for D<'_> {
    fn drop(&mut self) {
        self.1.set(self.1.get() * 10 + self.0);
    }
}

fn main() {
    let dropped = Cell::new(0);
    let mut m = HashMap::new();
    m.insert(1u8, D(1, &dropped));
    m.insert(1u8, D(3, &dropped));
    assert!(dropped.get() == 1);
    drop(m);
    assert!(dropped.get() == 13);
}
