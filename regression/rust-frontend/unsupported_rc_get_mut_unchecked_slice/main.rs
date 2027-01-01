#![feature(get_mut_unchecked)]
// Undefined behaviour through `a`, whose type is another: a `str` is UTF-8.
use std::rc::Rc;

fn main() {
    let a: Rc<str> = Rc::from("ab");
    let mut b: Rc<[u8]> = a.clone().into();
    unsafe { Rc::get_mut_unchecked(&mut b)[0] = 0xff };
    assert!(a.len() == 2);
}
