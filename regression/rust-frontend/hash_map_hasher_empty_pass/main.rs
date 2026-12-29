use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
struct Picky(u64);
impl Hasher for Picky {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            assert!(b != 7, "bad key");
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x100000001b3);
        }
    }
}
type Build = BuildHasherDefault<Picky>;

fn main() {
    let mut m: HashMap<u8, u8, Build> = HashMap::default();
    let s: HashSet<u8, Build> = HashSet::default();
    assert!(m.get(&7).is_none());
    assert!(m.get_mut(&7).is_none());
    assert!(!m.contains_key(&7) && !s.contains(&7));
    m.insert(1, 2);
    m.clear();
    assert!(m.get_key_value(&7).is_none());
}
