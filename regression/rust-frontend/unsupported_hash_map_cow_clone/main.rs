// The clone of a map calls the crate's `ToOwned` impl in an order that the model fixes.
use std::borrow::{Borrow, Cow};
use std::cell::Cell;
use std::collections::HashMap;

struct View<'a>(u8, &'a Cell<u8>);
struct Kept<'a>(View<'a>);
impl<'a> Borrow<View<'a>> for Kept<'a> {
    fn borrow(&self) -> &View<'a> {
        &self.0
    }
}
impl<'a> ToOwned for View<'a> {
    type Owned = Kept<'a>;
    fn to_owned(&self) -> Kept<'a> {
        if self.1.get() == 0 {
            self.1.set(self.0);
            assert!(self.0 != 1);
        }
        Kept(View(self.0, self.1))
    }
}

fn main() {
    let first = Cell::new(0);
    let mut map: HashMap<u8, Cow<View>> = HashMap::new();
    map.insert(1, Cow::Owned(Kept(View(1, &first))));
    map.insert(2, Cow::Owned(Kept(View(2, &first))));
    assert!(map.clone().len() == 2);
}
