use std::rc::Rc;

fn main() {
    let r = Rc::<u8>::new_zeroed();
    let r = unsafe { r.assume_init() };
    assert!(*r == 1);
}
