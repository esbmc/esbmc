// The size of the allocation is symbolic.
use std::sync::Arc;

fn main() {
    let (n, i) = (esbmc::any_usize(), esbmc::any_usize());
    esbmc::assume(i < n && n <= 1 << 20);
    let a: Arc<[u32]> = unsafe { Arc::new_zeroed_slice(n).assume_init() };
    let p = Arc::into_raw(a);
    let a = unsafe { Arc::from_raw(p) };
    assert!(a.len() == n && a[i] == 0);
}
