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
    let plain: &dyn Shape = &x;
    let send = unsafe { (&raw const plain).cast::<&(dyn Shape + Send)>().read() };
    assert!(send.area() == x);
    let again = unsafe { (&raw const send).cast::<&dyn Shape>().read() };
    assert!(again.area() == x);
}
