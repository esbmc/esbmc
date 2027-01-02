#![feature(get_mut_unchecked)]
use std::rc::Rc;

fn main() {
    let mut a: Rc<[u32]> = Rc::from([esbmc::any_u32(), 2].as_slice());
    unsafe {
        Rc::decrement_strong_count(Rc::as_ptr(&a));
        Rc::get_mut_unchecked(&mut a)[0] = 1;
    }
}
