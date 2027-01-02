use std::cell::Cell;
use std::fmt::{self, Debug};

struct Shown(Cell<bool>);
impl Debug for Shown {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.set(true);
        f.write_str("shown")
    }
}
// The output is not modelled, but an impl with an effect runs.
fn main() {
    let shown = Shown(Cell::new(false));
    let is_shown = esbmc::any_bool();
    let object: &dyn Debug = if is_shown { &shown } else { &2u16 };
    println!("{0:?} {0:p}", object);
    assert!(shown.0.get() == is_shown);
}
