// The bytes of 2^62 + 2 elements are those of 2, modulo 2^64.
use std::rc::Rc;

fn main() {
    let a: Rc<[u32]> = Rc::from([1, 2].as_slice());
    let p = std::ptr::slice_from_raw_parts(Rc::into_raw(a) as *const u32, (1 << 62) + 2);
    let a = unsafe { Rc::from_raw(p) };
    assert!(a[0] == 1);
}
