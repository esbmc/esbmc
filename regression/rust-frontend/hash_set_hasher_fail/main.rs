use std::collections::HashSet;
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
type Set<T> = HashSet<T, BuildHasherDefault<Fnv>>;

fn main() {
    let k = esbmc::any_u8();
    let mut a: Set<u8> = Set::with_hasher(Default::default());
    a.insert(1);
    a.insert(k);
    assert!(a.len() == 2);
}
