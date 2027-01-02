// The vtable names `u64`, but the allocation holds a `[u64; 2]`.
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
    let p = Arc::into_raw(Arc::new([esbmc::any_u64(), 1])) as *const u64;
    let p: *const dyn Value = p;
    let a = unsafe { Arc::from_raw(p) };
    assert!(a.get() <= u64::MAX);
}
