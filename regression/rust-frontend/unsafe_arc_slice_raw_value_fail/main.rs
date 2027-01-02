use std::sync::Arc;

fn main() {
    let x = esbmc::any_u16();
    let a: Arc<[u16]> = Arc::from([1, x].as_slice());
    let a = unsafe { Arc::from_raw(Arc::into_raw(a)) };
    assert!(a[1] != 7);
}
