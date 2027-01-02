use std::collections::HashMap;
use std::hash::{BuildHasher, BuildHasherDefault, Hasher};

#[derive(Default)]
struct Sum(u64);
impl Hasher for Sum {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            assert!(self.0 < 9);
            self.0 += u64::from(b);
        }
    }
}

#[derive(Default)]
struct Build(u64);
impl BuildHasher for Build {
    type Hasher = Sum;
    fn build_hasher(&self) -> Sum {
        Sum(self.0)
    }
}

fn main() {
    let other: HashMap<u8, u8, BuildHasherDefault<Sum>> = HashMap::default();
    let mut m: HashMap<u8, u8, Build> = HashMap::with_hasher(Build(9));
    assert!(m.insert(1, 2).is_none() && other.is_empty());
}
