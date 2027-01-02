use std::sync::Arc;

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
    let a: Arc<dyn Value> = match esbmc::any_u8() {
        0 => Arc::new(x as u8),
        1 => Arc::new(x),
        _ => Arc::new(()),
    };
    let y = a.get();
    let p = Arc::into_raw(a);
    let a = unsafe {
        Arc::increment_strong_count(p);
        Arc::from_raw(p)
    };
    assert!(Arc::strong_count(&a) == 2);
    assert!(a.get() == y && (y == x || y == x % 256 || y == 0));
    unsafe { Arc::decrement_strong_count(p) };
    assert!(Arc::strong_count(&a) == 1);
}
