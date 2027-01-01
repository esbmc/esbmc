use std::borrow::Borrow;
use std::cell::Cell;

struct Shrinks(Cell<bool>);
impl Borrow<str> for Shrinks {
    fn borrow(&self) -> &str {
        if self.0.replace(true) {
            "a"
        } else {
            "abc"
        }
    }
}

fn main() {
    let parts = [Shrinks(Cell::new(false)), Shrinks(Cell::new(false))];
    let s = parts.join("-");
    assert!(s == "abc-a");
    assert!(s.capacity() >= 7);
}
