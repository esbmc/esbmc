// `Arc::<[u8]>::default()` points into a static that all empty `Arc`s share.
use std::sync::Arc;

fn main() {
    let a: Arc<[u8]> = Arc::default();
    let p = Arc::into_raw(a);
    let a = unsafe { Arc::from_raw(p) };
    assert!(a.is_empty());
}
