// The value starts 32 bytes into the allocation, not 16.
use std::rc::Rc;

trait Value {
    fn get(&self) -> u64;
}
#[repr(align(32))]
struct Unit(u64);
impl Value for Unit {
    fn get(&self) -> u64 {
        self.0
    }
}

fn main() {
    let p: *const dyn Value = Rc::into_raw(Rc::new(Unit(3)));
    let a = unsafe { Rc::from_raw(p) };
    assert!(a.get() == 3);
}
