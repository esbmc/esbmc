// The address of a `Weak::new`, which is no `Arc`.
use std::sync::Arc;

fn main() {
    let a = unsafe { Arc::from_raw(usize::MAX as *const u8) };
    std::mem::forget(a);
}
