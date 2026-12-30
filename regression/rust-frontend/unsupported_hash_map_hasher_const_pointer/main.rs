use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

static mut CALLS: u64 = 0;
const CALLS_AT: *mut u64 = &raw mut CALLS;

#[derive(Default)]
struct Odd(u64);
impl Hasher for Odd {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        // SAFETY: there is one thread.
        unsafe {
            let calls = CALLS_AT.read() + 1;
            CALLS_AT.write(calls);
            self.0 = calls + bytes.len() as u64;
        }
    }
}

fn main() {
    let mut m: HashMap<u8, u8, BuildHasherDefault<Odd>> = HashMap::default();
    m.insert(1, 2);
    assert!(m.contains_key(&1));
}
