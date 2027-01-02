trait Value {
    fn get(&self) -> u8;
}
impl Value for u8 {
    fn get(&self) -> u8 {
        *self
    }
}

fn main() {
    let b: Box<dyn Value> = Box::new(3u8);
    let b = unsafe { Box::from_raw(Box::into_raw(b)) };
    assert!(b.get() == 3);
}
