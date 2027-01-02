// Both lengths have the same layout, but the allocation has three bytes that are written.
use std::rc::Rc;

fn main() {
    let a: Rc<[u8]> = Rc::from([1, 2, 3].as_slice());
    let p = std::ptr::slice_from_raw_parts(Rc::into_raw(a) as *const u8, 8);
    let a = unsafe { Rc::from_raw(p) };
    let i = esbmc::any_usize();
    esbmc::assume(i < 8);
    assert!(a[i] <= 255);
}
