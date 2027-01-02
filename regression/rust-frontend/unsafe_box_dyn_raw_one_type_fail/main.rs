// Right for one of the types behind the pointer only.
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
    let p = Box::into_raw(Box::new(esbmc::any_u64()));
    let p: *mut dyn Value = if esbmc::any_bool() { p } else { p as *mut u8 };
    let a = unsafe { Box::from_raw(p) };
    assert!(a.get() <= u64::MAX);
}
