// `println!` runs the `Debug` impl of the owned type, which is not an argument of `Cow`.
use std::borrow::{Borrow, Cow};
use std::fmt;

#[derive(Debug)]
struct View(u8);
struct Kept(View);
impl Borrow<View> for Kept {
    fn borrow(&self) -> &View {
        &self.0
    }
}
impl ToOwned for View {
    type Owned = Kept;
    fn to_owned(&self) -> Kept {
        Kept(View(self.0))
    }
}
impl fmt::Debug for Kept {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        assert!(self.0 .0 != 3);
        f.write_str("kept")
    }
}

fn main() {
    let view = View(esbmc::any_u8());
    println!("{:?}", Cow::Borrowed(&view));
    println!("{:?}", Cow::<View>::Owned(view.to_owned()));
}
