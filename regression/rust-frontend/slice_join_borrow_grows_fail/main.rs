use std::borrow::Borrow;
use std::cell::Cell;

struct Grows(Cell<bool>);
impl Borrow<str> for Grows {
    fn borrow(&self) -> &str {
        if self.0.replace(true) {
            "abc"
        } else {
            "a"
        }
    }
}

fn main() {
    let parts = [Grows(Cell::new(false)), Grows(Cell::new(false))];
    parts.join("-");
}
