// esbmc-oracle: random hasher
use std::collections::HashSet;
use std::fmt;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

static ORDER: AtomicU8 = AtomicU8::new(0);

#[derive(PartialEq, Eq, Hash)]
struct N(u8);
impl fmt::Debug for N {
    fn fmt(&self, _: &mut fmt::Formatter<'_>) -> fmt::Result {
        ORDER.store(ORDER.load(Relaxed) * 10 + self.0, Relaxed);
        Ok(())
    }
}
fn main() {
    let set = HashSet::from([N(1), N(2)]);
    let first = set.iter().next().unwrap().0;
    let _ = format!("{set:?}");
    let order = ORDER.load(Relaxed);
    assert!(order == first * 10 + (3 - first));
}
