// Other traits of core: operators and `Hasher`, each on two concrete types.
use std::{hash::Hasher, ops::Index};

struct Same([u8; 2]);
struct Swapped([u8; 2]);

impl Index<usize> for Same {
    type Output = u8;
    fn index(&self, i: usize) -> &u8 {
        &self.0[i]
    }
}
impl Index<usize> for Swapped {
    type Output = u8;
    fn index(&self, i: usize) -> &u8 {
        &self.0[1 - i]
    }
}

struct Length(u64);

impl Hasher for Length {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        self.0 += bytes.len() as u64;
    }
}

fn main() {
    let v = esbmc::any_u8();
    let swap = esbmc::any_bool();
    let (same, swapped) = (Same([v, 7]), Swapped([v, 7]));
    let pair: &dyn Index<usize, Output = u8> = if swap { &swapped } else { &same };
    let mut length = Length(0);
    let hasher: &mut dyn Hasher = &mut length;
    hasher.write(&[1, 2]);
    hasher.write_u32(5);
    assert!(hasher.finish() == 6);
    assert!(pair[0] == if swap { 7 } else { v });
}
