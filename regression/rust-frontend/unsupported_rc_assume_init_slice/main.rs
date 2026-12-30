use std::mem::MaybeUninit;
use std::rc::Rc;

fn main() {
    let r: Rc<[MaybeUninit<u8>]> = Rc::new([MaybeUninit::new(1), MaybeUninit::new(2)]);
    let r = unsafe { r.assume_init() };
    assert!(r[0] == 1);
}
