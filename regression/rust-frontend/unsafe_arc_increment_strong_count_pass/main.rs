use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(x);
    let p = Arc::as_ptr(&a);
    unsafe { Arc::increment_strong_count(p) };
    assert!(Arc::strong_count(&a) == 2);
    unsafe { Arc::decrement_strong_count(p) };
    assert!(Arc::strong_count(&a) == 1 && *a == x);
}
