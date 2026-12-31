use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

struct Fnv(u64);
impl Default for Fnv {
    fn default() -> Self {
        Fnv(0xcbf29ce484222325)
    }
}
impl Hasher for Fnv {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
}
type Map<K, V> = HashMap<K, V, BuildHasherDefault<Fnv>>;

fn main() {
    let mut m: Map<String, u8> = Map::with_capacity_and_hasher(4, Default::default());
    m.insert(String::from("ab"), 1);
    m.insert(String::from("c"), 2);
    assert!(m["ab"] == 1);
    assert!(m.get("c") == Some(&2) && m.get("d").is_none());
}
