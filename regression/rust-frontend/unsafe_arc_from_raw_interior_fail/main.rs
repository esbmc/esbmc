use std::sync::Arc;

fn main() {
    let arr = [0u32; 16];
    let p: *const u32 = &arr[10];
    let a = unsafe { Arc::from_raw(p) };
    std::mem::forget(a);
}
