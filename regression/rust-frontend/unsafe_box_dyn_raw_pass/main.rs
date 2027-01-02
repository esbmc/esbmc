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
impl Value for () {
    fn get(&self) -> u64 {
        0
    }
}

fn main() {
    let x = esbmc::any_u64();
    let a: Box<dyn Value> = match esbmc::any_u8() {
        0 => Box::new(x as u8),
        1 => Box::new(x),
        _ => Box::new(()),
    };
    let y = a.get();
    let p = Box::into_raw(a);
    let a = unsafe { Box::from_raw(p) };
    assert!(a.get() == y && (y == x || y == x % 256 || y == 0));
}
