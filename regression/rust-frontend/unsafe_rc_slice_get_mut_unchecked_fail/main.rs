#![feature(get_mut_unchecked)]
use std::rc::Rc;

fn main() {
    let (x, y) = (esbmc::any_u32(), esbmc::any_u32());
    let mut a: Rc<[u32]> = Rc::from([x, x].as_slice());
    let b = a.clone();
    unsafe { Rc::get_mut_unchecked(&mut a)[1] = y };
    assert!(b[1] == x);
}
