// A `Rc<u64>` has the same layout as a `Rc<u32>`, whose allocation ends in padding.
use std::rc::Rc;

fn main() {
    let p = Rc::into_raw(Rc::new(1u32)) as *const u64;
    let a = unsafe { Rc::from_raw(p) };
    let x = *a;
    assert!(x == x);
}
