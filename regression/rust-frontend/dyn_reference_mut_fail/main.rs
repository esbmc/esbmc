trait Shape {}
impl Shape for u8 {}

fn main() {
    let b = Box::into_raw(Box::new(7u8));
    let p: *mut dyn Shape = b;
    unsafe { drop(Box::from_raw(b)) };
    let q = &raw const p as *const &mut dyn Shape;
    let _r: &mut dyn Shape = unsafe { q.read() };
}
