use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

fn mix(x: u64) -> u64 {
    x + 1
}

struct Odd(u64, fn(u64) -> u64);
impl Default for Odd {
    fn default() -> Self {
        Odd(0, mix)
    }
}
impl Hasher for Odd {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        self.0 = (self.1)(bytes.len() as u64);
    }
}

fn main() {
    let mut m: HashMap<u8, u8, BuildHasherDefault<Odd>> = HashMap::default();
    m.insert(1, 2);
    assert!(m.contains_key(&1));
}
