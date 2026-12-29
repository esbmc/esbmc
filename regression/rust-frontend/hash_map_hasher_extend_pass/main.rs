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
    let a = esbmc::any_u8();
    let mut m: Map<u8, u8> = Map::default();
    m.extend([(1, 10), (a, 30)]);
    for v in m.values_mut() {
        *v += 1;
    }
    assert!(m[&a] == 31);
}
