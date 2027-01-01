use std::sync::Arc;

fn main() {
    let a: Arc<[u8]> = Arc::default();
    let p = Arc::into_raw(a) as *const u8;
    // The byte after the counts is in alloc's static, but no `Arc<u8>` is.
    let b = unsafe { Arc::from_raw(p) };
    assert!(*b == 0);
}
