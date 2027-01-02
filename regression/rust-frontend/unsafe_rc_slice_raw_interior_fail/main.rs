use std::rc::Rc;

fn main() {
    let a: Rc<[u8]> = Rc::from([1, 2, 3].as_slice());
    let p = Rc::into_raw(a) as *const u8;
    let p = std::ptr::slice_from_raw_parts(unsafe { p.add(1) }, 2);
    let a = unsafe { Rc::from_raw(p) };
    assert!(a[0] == 2);
}
