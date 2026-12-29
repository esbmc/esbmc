use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
struct H(u64);
impl Hasher for H {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for x in b {
            self.0 = self.0 * 31 + *x as u64;
        }
    }
}

fn main() {
    let mut m: HashMap<u8, u8, BuildHasherDefault<H>> = HashMap::default();
    m.insert(1, 2);
    assert!(m[&1] == 2);
}
