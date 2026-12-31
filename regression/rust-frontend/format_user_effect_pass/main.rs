use std::cell::Cell;
use std::fmt;

struct Counter(Cell<u8>);
impl fmt::Display for Counter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.set(self.0.get() + 1);
        f.write_str("c")
    }
}
fn main() {
    let c = Counter(Cell::new(0));
    let s = format!("{c}{c}");
    assert!(s == "cc");
    assert!(c.0.get() == 2);
}
