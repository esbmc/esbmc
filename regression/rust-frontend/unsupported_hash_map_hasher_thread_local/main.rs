use std::cell::Cell;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

thread_local! {
    static CALLS: Cell<u64> = const { Cell::new(0) };
}

#[derive(Default)]
struct Odd(u64);
impl Hasher for Odd {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        CALLS.with(|c| c.set(c.get() + 1));
        self.0 = CALLS.with(|c| c.get()) + bytes.len() as u64;
    }
}

fn main() {
    let mut m: HashMap<u8, u8, BuildHasherDefault<Odd>> = HashMap::default();
    m.insert(1, 2);
    assert!(m.contains_key(&1));
}
