use std::sync::Arc;

fn main() {
    let mut r = Arc::<u32>::new_uninit();
    Arc::get_mut(&mut r).unwrap().write(esbmc::any_u32());
    let r = unsafe { r.assume_init() };
    assert!(*r != 7);
}
