#![feature(allocator_api)]
use std::alloc::Global;
use std::sync::Arc;

fn main() {
    let x = esbmc::any_u16();
    let mut a = Arc::<[u16]>::new_uninit_slice_in(2, Global);
    for e in Arc::get_mut(&mut a).unwrap() {
        e.write(x);
    }
    let a = unsafe { a.assume_init() };
    assert!(a.len() == 2 && a[0] == x && a[1] == x);
    let z = unsafe { Arc::<[u16]>::new_zeroed_slice_in(3, Global).assume_init() };
    assert!(z.len() == 3 && z[2] == 0);
}
