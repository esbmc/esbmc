// The address of a `Weak::new`, which is no `Rc`.
use std::rc::Rc;

fn main() {
    let a = unsafe { Rc::from_raw(usize::MAX as *const u8) };
    std::mem::forget(a);
}
