use std::rc::Rc;

fn main() {
    let mut r = Rc::<u32>::new_uninit();
    Rc::get_mut(&mut r).unwrap().write(esbmc::any_u32());
    let r = unsafe { r.assume_init() };
    assert!(*r != 7);
}
