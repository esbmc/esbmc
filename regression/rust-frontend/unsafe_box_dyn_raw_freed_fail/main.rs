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
    let a: Box<dyn Value> = Box::new(3u8);
    let p = Box::into_raw(a);
    drop(unsafe { Box::from_raw(p) });
    drop(unsafe { Box::from_raw(p) });
}
