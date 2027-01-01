use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
struct Odd(u64);
impl Hasher for Odd {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        self.0 = RandomState::new().hash_one(bytes);
    }
}

fn main() {
    let mut m: HashMap<u8, u8, BuildHasherDefault<Odd>> = HashMap::default();
    m.insert(1, 2);
    assert!(m.contains_key(&1));
}
