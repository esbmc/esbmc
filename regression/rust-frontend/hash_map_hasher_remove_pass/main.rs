use std::collections::HashMap;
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
    let k = esbmc::any_u8();
    esbmc::assume(k != 7);
    m.insert(k, 3);
    let copy = m.clone();
    assert!(copy == m);
    assert!(m.remove_entry(&k) == Some((k, 3)) && m.remove(&k).is_none());
    assert!(m.is_empty() && copy.len() == 1);
}
