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
    let some = esbmc::any_bool();
    let o: Option<&dyn Shape> = if some { Some(&x) } else { None };
    let r: Option<&dyn Shape> = unsafe { *&raw const o };
    assert!(r.is_some() == some);
    assert!(r.map_or(x, |s| s.area()) == x);
}
