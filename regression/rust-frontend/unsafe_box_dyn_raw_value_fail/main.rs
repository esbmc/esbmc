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
    let a: Box<dyn Value> = if x > 255 { Box::new(x) } else { Box::new(x as u8) };
    let a = unsafe { Box::from_raw(Box::into_raw(a)) };
    assert!(a.get() != 300);
}
