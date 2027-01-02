// The vtable names `u8`, but the allocation holds a `[u8; 2]`.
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
    let p = Box::into_raw(Box::new([esbmc::any_u8(), 1])) as *mut u8;
    let p: *mut dyn Value = p;
    let a = unsafe { Box::from_raw(p) };
    assert!(a.get() < 256);
}
