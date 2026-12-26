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
    let s: &(dyn Shape + Send + Sync) = &x;
    let p: *const dyn Shape = s;
    let r: &dyn Shape = unsafe { *(&raw const p as *const &dyn Shape) };
    assert!(r.area() == x);
}
