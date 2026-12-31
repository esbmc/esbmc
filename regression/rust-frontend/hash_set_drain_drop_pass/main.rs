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
    let mut s = HashSet::from([D(1), D(2)]);
    let mut drain = s.drain();
    drop(drain.next());
    assert!(DROPPED.get() == 1 || DROPPED.get() == 2);
    drop(drain);
    assert!(DROPPED.get() == 12 || DROPPED.get() == 21);
    assert!(s.is_empty());
}
