use std::sync::Arc;

fn main() {
    let r = Arc::<u8>::new_zeroed();
    let r = unsafe { r.assume_init() };
    assert!(*r == 1);
}
