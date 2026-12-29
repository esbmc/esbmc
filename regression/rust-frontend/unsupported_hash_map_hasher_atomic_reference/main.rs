use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

static CALLS: AtomicU64 = AtomicU64::new(0);
static CALLS_AT: &AtomicU64 = &CALLS;

#[derive(Default)]
struct Odd(u64);
impl Hasher for Odd {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        self.0 = CALLS_AT.fetch_add(1, Ordering::Relaxed) + bytes.len() as u64;
    }
}

fn main() {
    let mut m: HashMap<u8, u8, BuildHasherDefault<Odd>> = HashMap::default();
    m.insert(1, 2);
    assert!(m.contains_key(&1));
}
