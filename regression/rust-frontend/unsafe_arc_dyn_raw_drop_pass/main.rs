use std::cell::Cell;
use std::sync::Arc;

trait Value {
    fn get(&self) -> u64;
}
struct Seen<'a>(&'a Cell<u8>);
impl Value for Seen<'_> {
    fn get(&self) -> u64 {
        self.0.get().into()
    }
}
impl Drop for Seen<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() + 1);
    }
}

fn main() {
    let seen = Cell::new(0);
    let a: Arc<dyn Value + '_> = Arc::new(Seen(&seen));
    let p = Arc::into_raw(a.clone());
    drop(a);
    assert!(seen.get() == 0);
    unsafe { Arc::decrement_strong_count(p) };
    assert!(seen.get() == 1);
}
