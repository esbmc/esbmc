use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let mut r = Arc::<u32>::new_uninit();
    Arc::get_mut(&mut r).unwrap().write(x);
    let other = Arc::clone(&r);
    let r = unsafe { r.assume_init() };
    assert!(*r == x && Arc::strong_count(&r) == 2);
    drop(other);
    assert!(Arc::try_unwrap(r) == Ok(x));
}
