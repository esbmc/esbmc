use std::sync::Arc;

fn main() {
    let a = Arc::new(esbmc::any_u8());
    let p = Arc::into_raw(a);
    let a = unsafe { Arc::from_raw(p) };
    std::mem::forget(a);
}
