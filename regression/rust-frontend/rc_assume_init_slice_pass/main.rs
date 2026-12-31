use std::mem::MaybeUninit;
use std::rc::Rc;

fn main() {
    let x = esbmc::any_u8();
    let r: Rc<[MaybeUninit<u8>]> = Rc::new([MaybeUninit::new(1), MaybeUninit::new(x)]);
    let r = unsafe { r.assume_init() };
    assert!(r[0] == 1 && r[1] == x);
}
