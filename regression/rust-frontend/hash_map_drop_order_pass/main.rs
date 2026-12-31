use std::cell::Cell;
use std::collections::HashMap;

struct D<'a>(u8, &'a Cell<u8>);
impl Drop for D<'_> {
    fn drop(&mut self) {
        self.1.set(self.0);
    }
}

fn main() {
    let last = Cell::new(0);
    let mut m = HashMap::new();
    m.insert(1u8, D(1, &last));
    m.insert(2u8, D(2, &last));
    drop(m);
    assert!(last.get() == 1 || last.get() == 2);
}
