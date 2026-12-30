use std::rc::Rc;

fn main() {
    let x = esbmc::any_u32();
    let mut r = Rc::<u32>::new_uninit();
    Rc::get_mut(&mut r).unwrap().write(x);
    let other = Rc::clone(&r);
    let r = unsafe { r.assume_init() };
    assert!(*r == x && Rc::strong_count(&r) == 2);
    drop(other);
    assert!(Rc::try_unwrap(r) == Ok(x));
}
