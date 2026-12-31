#![feature(thin_box)]
use std::boxed::ThinBox;
use std::hash::{Hash, Hasher};

trait Shape {}
impl Shape for u8 {}

struct Words(usize);
impl Hasher for Words {
    fn write(&mut self, _: &[u8]) {}
    fn write_usize(&mut self, word: usize) {
        self.0 = word;
    }
    fn finish(&self) -> u64 {
        0
    }
}

// Hashes the address of the value and that of its vtable.
fn main() {
    let b: ThinBox<dyn Shape> = ThinBox::new_unsize(1u8);
    let mut words = Words(0);
    (&*b as *const dyn Shape).hash(&mut words);
    assert!(words.0 < 1000);
}
