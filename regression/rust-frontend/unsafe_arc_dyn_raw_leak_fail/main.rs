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
    let a: Arc<dyn Value> = Arc::new(3u8);
    unsafe { Arc::increment_strong_count(Arc::as_ptr(&a)) };
}
