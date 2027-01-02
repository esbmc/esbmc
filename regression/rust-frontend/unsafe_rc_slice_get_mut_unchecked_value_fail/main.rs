#![feature(get_mut_unchecked)]
// `b` points to the same bytes as `bool`s, and 2 is not one.
use std::rc::Rc;

fn main() {
    let mut a: Rc<[u8]> = Rc::from([0, 1].as_slice());
    let b = unsafe { Rc::from_raw(Rc::into_raw(a.clone()) as *const [bool]) };
    unsafe { Rc::get_mut_unchecked(&mut a)[1] = 2 };
    let x = b[1];
    assert!(x || !x);
}
