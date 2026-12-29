use std::mem::ManuallyDrop;
trait Shape {}
impl Shape for u32 {}

fn main() {
    let b = Box::into_raw(Box::new(7u32));
    let p: *const dyn Shape = b;
    let m = ManuallyDrop::new(unsafe { &*p });
    unsafe { drop(Box::from_raw(b)) };
    let _n = unsafe { (&raw const m).read() };
}
