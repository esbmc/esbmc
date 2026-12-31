#![feature(allocator_api)]
use std::alloc::Global;

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n > isize::MAX as usize / 4);
    let a = Box::<[u32]>::try_new_uninit_slice(n).is_err();
    let b = Box::<[u32]>::try_new_zeroed_slice(n).is_err();
    let c = Box::<[u32]>::try_new_uninit_slice_in(n, Global).is_err();
    let d = Box::<[u32]>::try_new_zeroed_slice_in(n, Global).is_err();
    assert!(!a || !b || !c || !d);
}
