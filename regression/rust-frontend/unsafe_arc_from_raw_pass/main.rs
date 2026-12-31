use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let a = Arc::new(x);
    let b = Arc::clone(&a);
    let p = Arc::into_raw(a);
    let a = unsafe { Arc::from_raw(p) };
    assert!(*a == x && Arc::ptr_eq(&a, &b));
    assert!(Arc::strong_count(&a) == 2);
}
