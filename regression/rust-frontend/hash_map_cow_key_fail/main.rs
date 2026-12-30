use std::borrow::Cow;
use std::collections::HashSet;

fn main() {
    let x = esbmc::any_u8();
    let mut set: HashSet<Cow<u8>> = HashSet::new();
    set.insert(Cow::Borrowed(&7));
    set.insert(Cow::Owned(x));
    assert!(set.len() == 2);
}
