#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let mut a = Rc::<[u16]>::new_uninit_slice_in(2, Global);
    Rc::get_mut(&mut a).unwrap()[0].write(esbmc::any_u16());
    let _a = unsafe { a.assume_init() };
}
