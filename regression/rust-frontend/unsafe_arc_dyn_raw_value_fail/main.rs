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

fn main() {
    let x = esbmc::any_u64();
    let a: Arc<dyn Value> = if x > 255 { Arc::new(x) } else { Arc::new(x as u8) };
    let a = unsafe { Arc::from_raw(Arc::into_raw(a)) };
    assert!(a.get() != 300);
}
