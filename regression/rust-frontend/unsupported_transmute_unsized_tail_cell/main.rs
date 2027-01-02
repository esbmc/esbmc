use std::cell::Cell;
use std::mem::transmute;

struct Tail<T: ?Sized> {
    a: Cell<bool>,
    b: u16,
    t: T,
}

fn main() {
    // rustc places `b` first, so `a` is 2, which is no `bool`.
    let s = unsafe { transmute::<[u8; 4], Tail<u8>>([1, 0, 2, 0]) };
    assert!(s.a.get() || !s.a.get());
}
