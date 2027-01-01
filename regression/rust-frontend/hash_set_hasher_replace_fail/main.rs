use std::collections::HashSet;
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
    let mut s: HashSet<u8, Build> = HashSet::default();
    let k = esbmc::any_u8();
    assert!(s.replace(k).is_none());
}
