use std::sync::Arc;

fn main() {
    let x = esbmc::any_u8();
    let a = Arc::new(x);
    let p = Arc::into_raw(a);
    unsafe { Arc::decrement_strong_count(p) };
    let a = unsafe { Arc::from_raw(p) };
    assert!(*a == x);
}
