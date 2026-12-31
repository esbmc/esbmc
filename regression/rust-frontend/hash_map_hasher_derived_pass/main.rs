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

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Key {
    Id(u16),
    At { x: i8, y: bool },
}

fn main() {
    let x = esbmc::any_i8();
    let y = esbmc::any_bool();
    let mut m = Map::with_hasher(BuildHasherDefault::default());
    m.insert(Key::Id(3), 1);
    m.insert(Key::At { x, y }, 2);
    assert!(m.len() == 2);
    assert!(m.get(&Key::At { x, y: !y }).is_none());
    assert!(m[&Key::At { x, y }] == 2);
}
