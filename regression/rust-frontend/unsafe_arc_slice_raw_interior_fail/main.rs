use std::sync::Arc;

fn main() {
    let a: Arc<[u8]> = Arc::from([1, 2, 3].as_slice());
    let p = Arc::into_raw(a) as *const u8;
    let p = std::ptr::slice_from_raw_parts(unsafe { p.add(1) }, 2);
    let a = unsafe { Arc::from_raw(p) };
    assert!(a[0] == 2);
}
