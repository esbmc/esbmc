use std::collections::HashSet;

#[derive(Eq, Hash)]
struct Key(u8);
impl PartialEq for Key {
    fn eq(&self, other: &Self) -> bool {
        self.0 / 2 == other.0 / 2
    }
}
fn main() {
    let mut s = HashSet::new();
    s.insert(Key(2));
    assert!(!s.insert(Key(3)));
}
