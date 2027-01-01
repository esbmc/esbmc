use std::cell::Cell;
use std::mem::ManuallyDrop;

struct Add<'a>(&'a Cell<u32>, u32);
impl Drop for Add<'_> {
    fn drop(&mut self) {
        self.0.set(self.0.get() * 10 + self.1);
    }
}

trait Value {
    fn value(&self) -> u32;
}
impl Value for Add<'_> {
    fn value(&self) -> u32 {
        self.1
    }
}
impl Value for u32 {
    fn value(&self) -> u32 {
        *self
    }
}

fn main() {
    let calls = Cell::new(0);
    let mut add = ManuallyDrop::new(Add(&calls, 7));
    let mut number = ManuallyDrop::new(8);
    let value: &mut ManuallyDrop<dyn Value> = if esbmc::any_bool() { &mut add } else { &mut number };
    let expected = value.value();
    unsafe { ManuallyDrop::drop(value) };
    assert!(calls.get() == if expected == 7 { 7 } else { 0 });
}
