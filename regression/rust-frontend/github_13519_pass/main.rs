trait Shape {
    fn area(&self) -> u32;
}
impl Shape for u32 {
    fn area(&self) -> u32 {
        *self
    }
}

fn main() {
    let x = esbmc::any_u32();
    let b = Box::into_raw(Box::new(x));
    let p: *const dyn Shape = b;
    let r: &dyn Shape = unsafe { *(&raw const p as *const &dyn Shape) };
    assert!(r.area() == x);
    unsafe { drop(Box::from_raw(b)) };
}
