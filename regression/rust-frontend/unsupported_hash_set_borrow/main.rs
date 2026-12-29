use std::borrow::Borrow;
use std::collections::HashSet;

#[derive(PartialEq, Eq, Hash)]
struct Key(u8, u8);
impl Borrow<u8> for Key {
    fn borrow(&self) -> &u8 {
        &self.0
    }
}
fn main() {
    let s = HashSet::from([Key(1, 2)]);
    assert!(s.contains(&1u8));
}
