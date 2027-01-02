// std hashes a `Cow` through the crate's `Borrow` impl, which the model would not call.
use std::borrow::{Borrow, Cow};
use std::collections::HashSet;

#[derive(PartialEq, Eq, Hash)]
struct View(u8);
struct Kept(View);
impl Borrow<View> for Kept {
    fn borrow(&self) -> &View {
        panic!("borrow")
    }
}
impl ToOwned for View {
    type Owned = Kept;
    fn to_owned(&self) -> Kept {
        Kept(View(self.0))
    }
}

fn main() {
    let mut set: HashSet<Cow<View>> = HashSet::new();
    assert!(set.insert(Cow::Owned(Kept(View(1)))));
}
