use std::cell::Cell;
use std::fmt::{self, Write};

struct Fails;
impl fmt::Debug for Fails {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        Err(fmt::Error)
    }
}
struct L<'a>(&'a Cell<u8>);
impl fmt::Debug for L<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let count = |_| {
            self.0.set(self.0.get() + 1);
            Fails
        };
        f.debug_list()
            .entries([(), (), ()].iter().map(count))
            .finish()
    }
}
fn main() {
    let taken = Cell::new(0);
    let mut s = String::new();
    assert!(write!(s, "{:?}", L(&taken)).is_err());
    assert!(s == "[");
    assert!(taken.get() == 3);
}
