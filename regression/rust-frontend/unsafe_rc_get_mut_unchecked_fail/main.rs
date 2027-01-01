#![feature(get_mut_unchecked)]
use std::rc::Rc;

fn main() {
    let (x, y) = (esbmc::any_u32(), esbmc::any_u32());
    let mut a = Rc::new(x);
    let b = a.clone();
    *unsafe { Rc::get_mut_unchecked(&mut a) } = y;
    assert!(*b == x);
}
