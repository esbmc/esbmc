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

fn leak() {
    let a: Box<dyn Value> = Box::new(3u8);
    let a = unsafe { Box::from_raw(Box::into_raw(a)) };
    let _p = Box::into_raw(a);
}

fn main() {
    leak();
}
