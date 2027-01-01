use std::sync::Arc;
fn main() {
    let a: Arc<[u8]> = Arc::default();
    let p = Arc::into_raw(a) as *const u8;
    let v = unsafe { *p.add(1) };
    assert!(v == v);
}
