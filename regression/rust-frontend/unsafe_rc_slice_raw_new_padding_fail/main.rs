// `Rc::new` moves the array in; the allocation ends in four bytes of padding.
use std::rc::Rc;

fn main() {
    let a: Rc<[u32]> = Rc::new([1]);
    let p = std::ptr::slice_from_raw_parts(Rc::into_raw(a) as *const u32, 2);
    let a = unsafe { Rc::from_raw(p) };
    let x = a[1];
    assert!(x == x);
}
