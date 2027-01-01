#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let x = esbmc::any_u32();
    let mut a = Arc::<u32>::new_uninit_in(Global);
    Arc::get_mut(&mut a).unwrap().write(x);
    assert!(*unsafe { a.assume_init() } == x);
    assert!(*unsafe { Arc::<u32>::new_zeroed_in(Global).assume_init() } == 0);
    assert!(*Arc::try_new_in(x, Global).unwrap() == x && *Arc::try_new(x).unwrap() == x);
    assert!(*Arc::pin_in(x, Global) == x);
}
