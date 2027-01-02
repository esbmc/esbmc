#![feature(get_mut_unchecked)]
use std::rc::Rc;

fn main() {
    let mut a: Rc<str> = Rc::from("a1b");
    let b = a.clone();
    unsafe { Rc::get_mut_unchecked(&mut a) }.make_ascii_uppercase();
    assert!(b.as_bytes() == b"A1B" && a.len() == 3);
}
