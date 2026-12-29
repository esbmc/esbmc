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
struct Maps {
    before: u8,
    own: HashMap<u8, u8, BuildHasherDefault<Fnv>>,
    random: HashMap<u8, u8>,
    after: u8,
}

fn main() {
    let k = esbmc::any_u8();
    let mut maps = Box::new(Maps {
        before: 1,
        own: HashMap::default(),
        random: HashMap::new(),
        after: 2,
    });
    maps.own.insert(k, 3);
    maps.random.insert(4, k);
    for (_, v) in &maps.random {
        maps.after = *v;
    }
    for (_, v) in &maps.own {
        maps.before += *v;
    }
    assert!(maps.before == 4 && maps.after == k);
    assert!(maps.own[&k] == 3 && maps.random[&4] == k);
}
