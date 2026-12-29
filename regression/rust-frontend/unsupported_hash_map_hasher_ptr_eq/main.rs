use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

static A: [u8; 4] = [7; 4];
static B: [u8; 4] = [7; 4];

#[derive(Default)]
struct Odd(u64);
impl Hasher for Odd {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        if bytes.len() == 4 && std::ptr::eq(&bytes[0], &B[0]) {
            self.0 = u64::MAX / 3;
        }
    }
}

fn main() {
    let mut m: HashMap<&[u8; 4], u8, BuildHasherDefault<Odd>> = HashMap::default();
    m.insert(&A, 1);
    assert!(m.contains_key(&&B));
}
