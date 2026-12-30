use std::sync::Arc;

fn main() {
    let r = Arc::<u32>::new_uninit();
    let r = unsafe { r.assume_init() };
    assert!(Arc::strong_count(&r) == 1);
}
