use std::cell::Cell;
use std::fmt::{self, Display};

struct Counter(Cell<u8>);
impl Display for Counter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.set(self.0.get() + 1);
        f.write_str("counted")
    }
}
// Each placeholder calls the impl once.
fn main() {
    let counter = Counter(Cell::new(0));
    let object: &dyn Display = &counter;
    let text = format!("{object}{object}");
    assert!(text.len() == 14);
    assert!(counter.0.get() == 1);
}
