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
    let mut boxed: Box<dyn Shape> = Box::new(1u32);
    let slot = (&raw mut boxed).cast::<*mut dyn Shape>();
    let other = Box::into_raw(Box::new([x, 1]));
    unsafe {
        drop(Box::from_raw(slot.read().cast::<u32>()));
        slot.write(other.cast::<u32>());
    }
    assert!(boxed.area() == x);
}
