use std::collections::HashMap;
use std::hash::{Hash, Hasher};

#[derive(PartialEq, Eq)]
struct Key(u8);
impl Hash for Key {
    fn hash<H: Hasher>(&self, state: &mut H) {
        esbmc::any_u8().hash(state);
    }
}
fn main() {
    let mut m = HashMap::new();
    m.insert(Key(1), 1u8);
    assert!(m.contains_key(&Key(1)));
}
