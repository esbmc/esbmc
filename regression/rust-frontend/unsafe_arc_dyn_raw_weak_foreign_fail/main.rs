use std::sync::Weak;

trait Value {
    fn get(&self) -> u64;
}
impl Value for u8 {
    fn get(&self) -> u64 {
        (*self).into()
    }
}
impl Value for u64 {
    fn get(&self) -> u64 {
        *self
    }
}

fn main() {
    let x = esbmc::any_u64();
    let p: *const dyn Value = &x;
    let w = unsafe { Weak::from_raw(p) };
    assert!(w.upgrade().is_none());
}
