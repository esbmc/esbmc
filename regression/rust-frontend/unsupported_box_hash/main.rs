use std::hash::{Hash, Hasher};
struct Last(u8);
impl Hasher for Last {
    fn finish(&self) -> u64 {
        self.0 as u64
    }
    fn write(&mut self, bytes: &[u8]) {
        self.0 = bytes[0];
    }
}
fn main() {
    let mut h = Last(0);
    Box::new(esbmc::any_u8()).hash(&mut h);
    assert!(h.finish() < 256);
}
