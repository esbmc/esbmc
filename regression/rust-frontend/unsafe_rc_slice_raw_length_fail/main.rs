// The allocation has room for two elements, not for the four of the pointer.
use std::rc::Rc;

fn main() {
    let a: Rc<[u32]> = Rc::from([1, 2].as_slice());
    let p = std::ptr::slice_from_raw_parts(Rc::into_raw(a) as *const u32, 4);
    let a = unsafe { Rc::from_raw(p) };
    assert!(a[0] == 1);
}
