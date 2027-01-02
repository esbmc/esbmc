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
    let mut x = esbmc::any_u64();
    let p: *mut dyn Value = &mut x;
    drop(unsafe { Box::from_raw(p) });
}
