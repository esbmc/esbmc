trait Shape {}
impl Shape for u32 {}

fn main() {
    let b = Box::into_raw(Box::new(7u32));
    let p: *const dyn Shape = b;
    unsafe { drop(Box::from_raw(b)) };
    let c = unsafe { (&raw const p as *const Box<dyn Shape>).read() };
    std::mem::forget(c);
}
