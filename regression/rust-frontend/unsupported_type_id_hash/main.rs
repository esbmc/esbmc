use std::any::TypeId;
use std::hash::{Hash, Hasher};

struct Sum(u64);
impl Hasher for Sum {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for b in bytes {
            self.0 = self.0.wrapping_add(*b as u64);
        }
    }
}

fn main() {
    let mut sum = Sum(0);
    TypeId::of::<u8>().hash(&mut sum);
    assert!(sum.finish() == 0);
}
