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

fn main() {
    let mut m: HashMap<u8, u32, BuildHasherDefault<Fnv>> = HashMap::default();
    m.insert(1, 10);
    let p: *const u32 = &m[&1];
    m.insert(2, 20);
    m.insert(3, 30);
    // SAFETY: the table has room for three entries, so none moved.
    assert!(unsafe { *p } == 10);
}
