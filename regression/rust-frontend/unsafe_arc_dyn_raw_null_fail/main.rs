use std::sync::Arc;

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
    let p: *const dyn Value = std::ptr::null::<u8>();
    let a = unsafe { Arc::from_raw(p) };
    assert!(a.get() == 1);
}
