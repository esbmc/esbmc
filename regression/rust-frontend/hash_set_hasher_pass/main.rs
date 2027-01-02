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
    let mut a = Set::default();
    a.insert(1);
    a.insert(k);
    let b: Set<u8> = Set::from_iter([1, 2]);
    assert!(a.contains(&k) && a.len() == if k == 1 { 1 } else { 2 });
    assert!(a.is_subset(&b) == (k == 1 || k == 2));
    assert!((&a & &b).contains(&1));
    assert!(a.take(&k) == Some(k) && !a.remove(&k));
}
