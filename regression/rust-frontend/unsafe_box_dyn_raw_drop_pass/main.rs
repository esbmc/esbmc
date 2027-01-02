use std::cell::Cell;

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
    let a: Box<dyn Value + '_> = Box::new(Seen(&seen));
    let a = unsafe { Box::from_raw(Box::into_raw(a)) };
    assert!(seen.get() == 0);
    drop(a);
    assert!(seen.get() == 1);
}
