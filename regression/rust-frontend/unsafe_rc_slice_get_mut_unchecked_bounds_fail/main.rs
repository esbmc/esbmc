#![feature(get_mut_unchecked)]
use std::rc::Rc;

fn main() {
    let i = esbmc::any_usize();
    esbmc::assume(i <= 2);
    let mut a: Rc<[u8]> = Rc::from([1, 2].as_slice());
    unsafe { Rc::get_mut_unchecked(&mut a)[i] = 3 };
}
