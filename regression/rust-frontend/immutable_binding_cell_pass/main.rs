use std::cell::{Cell, UnsafeCell};

fn main() {
    let v = esbmc::any_u32();
    let c = Cell::new(0u32);
    c.set(v);
    unsafe { *c.as_ptr() ^= 1 };
    assert!(c.get() == v ^ 1);
    let u = UnsafeCell::new([0u32; 2]);
    unsafe { (u.get() as *mut u32).add(1).write(v) };
    assert!(unsafe { (*u.get())[1] } == v);
}
