use std::borrow::Borrow;
use std::collections::HashMap;

#[derive(PartialEq, Eq, Hash)]
struct Key(u8, u8);
impl Borrow<u8> for Key {
    fn borrow(&self) -> &u8 {
        &self.0
    }
}
fn main() {
    let mut m = HashMap::new();
    m.insert(Key(1, 2), 1u8);
    assert!(m.contains_key(&1u8));
}
