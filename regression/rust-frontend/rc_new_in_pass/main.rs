#![feature(allocator_api)]
use std::alloc::Global;
use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let mut a = Rc::<u32>::new_uninit_in(Global);
    Rc::get_mut(&mut a).unwrap().write(x);
    assert!(*unsafe { a.assume_init() } == x);
    assert!(*unsafe { Rc::<u32>::new_zeroed_in(Global).assume_init() } == 0);
    assert!(*Rc::try_new_in(x, Global).unwrap() == x && *Rc::try_new(x).unwrap() == x);
    assert!(*Rc::pin_in(x, Global) == x);
}
