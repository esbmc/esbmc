use std::collections::HashSet;

#[derive(PartialEq, Eq, Hash)]
struct Key(u8);
impl Clone for Key {
    fn clone(&self) -> Self {
        assert!(self.0 != esbmc::any_u8());
        Key(self.0)
    }
}
fn main() {
    let s = HashSet::from([Key(1)]);
    assert!((&s | &s).len() == 1);
}
