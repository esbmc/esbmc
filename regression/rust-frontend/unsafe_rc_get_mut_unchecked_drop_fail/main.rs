#![feature(get_mut_unchecked)]
// The write drops the old value, and frees the box that `p` points into.
use std::rc::Rc;

fn main() {
    let mut a = Rc::new(Box::new(esbmc::any_u32()));
    let p: *const u32 = &**a;
    *unsafe { Rc::get_mut_unchecked(&mut a) } = Box::new(1);
    assert!(unsafe { *p } == 1);
}
