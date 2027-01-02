#![feature(get_mut_unchecked)]
use std::sync::Arc;

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i <= 2);
    let mut a: Arc<[u8]> = Arc::from([1, 2].as_slice());
    unsafe { Arc::get_mut_unchecked(&mut a)[i] = 3 };
}
