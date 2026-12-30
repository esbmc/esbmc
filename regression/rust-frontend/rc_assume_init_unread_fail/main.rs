use std::rc::Rc;

fn main() {
    let r = Rc::<u32>::new_uninit();
    let r = unsafe { r.assume_init() };
    assert!(Rc::strong_count(&r) == 1);
}
