#![feature(get_mut_unchecked)]
use std::sync::Arc;

fn main() {
    let mut a: Arc<[u32]> = Arc::from([esbmc::any_u32(), 2].as_slice());
    unsafe {
        Arc::decrement_strong_count(Arc::as_ptr(&a));
        Arc::get_mut_unchecked(&mut a)[0] = 1;
    }
}
