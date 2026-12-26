use std::cell::Cell;
use std::collections::HashSet;

thread_local!(static DROPPED: Cell<u8> = const { Cell::new(0) });

#[derive(PartialEq, Eq, Hash)]
struct D(u8);
impl Drop for D {
    fn drop(&mut self) {
        DROPPED.set(DROPPED.get() * 10 + self.0);
    }
}

fn main() {
    drop(HashSet::from([D(1), D(2)]));
    assert!(DROPPED.get() == 21);
}
