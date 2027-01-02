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
    let p = Arc::into_raw(Arc::new([1u8, 2])) as *const u8;
    let p: *const dyn Value = unsafe { p.add(1) };
    let a = unsafe { Arc::from_raw(p) };
    assert!(a.get() == 2);
}
