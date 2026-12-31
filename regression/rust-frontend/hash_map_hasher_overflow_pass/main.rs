use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Default)]
struct H(u32);
impl Hasher for H {
    fn finish(&self) -> u64 {
        self.0 as u64
    }
    fn write(&mut self, b: &[u8]) {
        for x in b {
            self.0 = self.0 * 0x200 + *x as u32;
        }
    }
}

fn main() {
    let mut m: HashMap<u32, u8, BuildHasherDefault<H>> = HashMap::default();
    let k = esbmc::any_u32();
    esbmc::assume(k < 0x20);
    m.insert(k, 1);
    assert!(m.contains_key(&k));
}
