use std::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_u8());
    let p = Arc::as_ptr(&a);
    unsafe { Arc::increment_strong_count(p) };
    unsafe { Arc::increment_strong_count(p) };
    unsafe { Arc::decrement_strong_count(p) };
    assert!(Arc::strong_count(&a) == 1);
}
