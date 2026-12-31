// In 2024 the scrutinee of `if let` is dropped before the `else` block, and in
// earlier editions after it.
use std::cell::Cell;

struct Guard<'a>(&'a Cell<u8>);
impl Guard<'_> {
    fn get(&self) -> Option<u8> {
        None
    }
}
impl Drop for Guard<'_> {
    fn drop(&mut self) {
        self.0.set(1);
    }
}

fn main() {
    let dropped = Cell::new(0);
    if let Some(_) = Guard(&dropped).get() {
    } else {
        assert!(dropped.get() == 1);
    };
}
