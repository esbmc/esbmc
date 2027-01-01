#![feature(get_mut_unchecked)]
use std::rc::Rc;

fn main() {
    let mut a = Rc::new(esbmc::any_u32());
    unsafe {
        Rc::decrement_strong_count(Rc::as_ptr(&a));
        *Rc::get_mut_unchecked(&mut a) = 1;
    }
}
