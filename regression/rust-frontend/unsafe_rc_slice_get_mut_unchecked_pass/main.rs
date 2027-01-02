#![feature(get_mut_unchecked)]
use std::rc::Rc;

fn main() {
    let (x, y, i) = (esbmc::any_u32(), esbmc::any_u32(), esbmc::any_usize());
    esbmc::assume(i < 2);
    let mut a: Rc<[u32]> = Rc::from([x, x].as_slice());
    let b = a.clone();
    unsafe { Rc::get_mut_unchecked(&mut a)[i] = y };
    assert!(b[i] == y && b[1 - i] == x && a.len() == 2);
    assert!(Rc::strong_count(&a) == 2);
}
