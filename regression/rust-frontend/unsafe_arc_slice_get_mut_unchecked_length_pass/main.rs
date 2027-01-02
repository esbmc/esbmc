#![feature(get_mut_unchecked)]
// The length is symbolic.
use std::sync::Arc;

fn main() {
    let (n, i, x) = (esbmc::any_usize(), esbmc::any_usize(), esbmc::any_u8());
    esbmc::assume(i < n && n <= 1 << 20);
    let mut a: Arc<[u8]> = unsafe { Arc::new_zeroed_slice(n).assume_init() };
    let b = a.clone();
    unsafe { Arc::get_mut_unchecked(&mut a)[i] = x };
    assert!(b.len() == n && b[i] == x);
}
