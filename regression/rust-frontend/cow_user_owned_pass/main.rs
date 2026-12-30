// The owned form of a type of the crate is another type, with its own methods.
use std::borrow::{Borrow, Cow};

struct View(u8);
struct Kept {
    view: View,
    copies: u8,
}
impl Borrow<View> for Kept {
    fn borrow(&self) -> &View {
        &self.view
    }
}
impl ToOwned for View {
    type Owned = Kept;
    fn to_owned(&self) -> Kept {
        Kept { view: View(self.0), copies: 1 }
    }
}

fn main() {
    let view = View(esbmc::any_u8());
    let mut c = Cow::Borrowed(&view);
    assert!(c.0 == view.0);
    c.to_mut().copies += 1;
    c.to_mut().view.0 ^= 1;
    assert!(c.0 == view.0 ^ 1);
    assert!(c.into_owned().copies == 2);
}
