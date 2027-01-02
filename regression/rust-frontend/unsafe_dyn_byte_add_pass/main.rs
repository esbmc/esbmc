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
    let x = [esbmc::any_u64(), 1];
    let p: *const dyn Value = &x[0];
    let p = unsafe { p.byte_add(8) };
    assert!(unsafe { (*p).get() } == 1 && unsafe { (*p.byte_sub(8)).get() } == x[0]);
}
