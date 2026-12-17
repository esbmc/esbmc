use std::ptr::{self, NonNull};

struct Holder {
    p: *const u8,
}

const NULL: *const u32 = ptr::null();
const CAST_NULL: *const u8 = 0 as *const u8;

fn main() {
    let p: *const u8 = ptr::null();
    let q: *mut u32 = ptr::null_mut();
    assert!(p.is_null());
    assert!(q.is_null());
    assert!(NULL.is_null());
    assert!(CAST_NULL.is_null());
    assert!(p == ptr::null());
    assert!(p as usize == 0);
    assert!(q.addr() == 0);

    let x = 7u8;
    let r: *const u8 = &x;
    assert!(!r.is_null());
    assert!(r != p);
    assert!(r as usize != 0);

    assert!(NonNull::new(q).is_none());
    assert!(NonNull::new(r as *mut u8).is_some());

    let h = Holder { p: ptr::null() };
    assert!(h.p.is_null());
    let h = Holder { p: r };
    assert!(!h.p.is_null());

    // An offset of zero is allowed on a null pointer.
    assert!(unsafe { p.add(0) }.is_null());
    let _ = unsafe { r.read() };
}
