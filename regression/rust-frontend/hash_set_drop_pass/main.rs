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
    let mut s = HashSet::from([D(1)]);
    assert!(!s.insert(D(1)) && DROPPED.get() == 1);
    s.insert(D(2));
    drop(s);
    assert!(DROPPED.get() == 112 || DROPPED.get() == 121);
}
