use std::sync::Arc;

fn main() {
    let x = [esbmc::any_u32(), 1];
    let p: *const [u32] = &x;
    let a = unsafe { Arc::from_raw(p) };
    assert!(a[1] == 1);
}
