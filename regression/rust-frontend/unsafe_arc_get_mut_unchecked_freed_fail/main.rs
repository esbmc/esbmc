#![feature(get_mut_unchecked)]
use std::sync::Arc;

fn main() {
    let mut a = Arc::new(esbmc::any_u32());
    unsafe {
        Arc::decrement_strong_count(Arc::as_ptr(&a));
        *Arc::get_mut_unchecked(&mut a) = 1;
    }
}
