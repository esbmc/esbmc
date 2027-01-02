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
    let p: *mut dyn Value = std::ptr::null_mut::<u8>();
    let a = unsafe { Box::from_raw(p) };
    assert!(a.get() == 2);
}
