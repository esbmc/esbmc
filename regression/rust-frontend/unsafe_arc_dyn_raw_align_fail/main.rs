// The allocation has the size that the `dyn` gives, but the alignment of a `u128`.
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
impl Value for [u64; 2] {
    fn get(&self) -> u64 {
        self[0]
    }
}

fn main() {
    let p = Arc::into_raw(Arc::new(1u128)) as *const [u64; 2];
    let p: *const dyn Value = p;
    let a = unsafe { Arc::from_raw(p) };
    assert!(a.get() == 1);
}
