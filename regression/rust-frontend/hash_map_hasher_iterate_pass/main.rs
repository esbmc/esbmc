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
    esbmc::assume(a > 1 && a < 100);
    let m: Map<u8, u8> = [(1, 10), (a, 20)].into_iter().collect();
    let mut sum = 0;
    for (k, v) in &m {
        sum += *k + *v;
    }
    assert!(sum == a + 31);
}
