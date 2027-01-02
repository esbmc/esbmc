use std::mem::transmute;

struct Tail<T: ?Sized> {
    a: u8,
    b: u16,
    t: T,
}

fn main() {
    // rustc places `b` first, so `a` is 2; the frontend keeps the declared order.
    let s = unsafe { transmute::<[u8; 4], Tail<u8>>([1, 0, 2, 3]) };
    assert!(s.a == 1 && s.t == 3);
}
