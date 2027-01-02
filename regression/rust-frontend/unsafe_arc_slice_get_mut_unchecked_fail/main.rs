#![feature(get_mut_unchecked)]
use std::sync::Arc;

fn main() {
    let (x, y) = (esbmc::any_u32(), esbmc::any_u32());
    let mut a: Arc<[u32]> = Arc::from([x, x].as_slice());
    let b = a.clone();
    unsafe { Arc::get_mut_unchecked(&mut a)[1] = y };
    assert!(b[1] == x);
}
