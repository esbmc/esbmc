use std::mem::MaybeUninit;
use std::rc::Rc;

#[derive(Clone)]
struct Part {
    a: u8,
    b: MaybeUninit<u8>,
}

fn main() {
    let mut r = Rc::new(Part { a: 1, b: MaybeUninit::uninit() });
    let _weak = Rc::downgrade(&r);
    Rc::make_mut(&mut r).a = 2;
    assert!(unsafe { r.b.assume_init() } < 255 || r.a == 2);
}
