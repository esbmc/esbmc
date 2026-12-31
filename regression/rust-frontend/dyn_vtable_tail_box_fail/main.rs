use std::mem::ManuallyDrop;

trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}
struct Tail<T: ?Sized>(u8, T);

fn main() {
    let mut b: ManuallyDrop<Box<Tail<dyn B>>> = ManuallyDrop::new(Box::new(Tail(1, 7u8)));
    let a: ManuallyDrop<Box<Tail<dyn A>>> = ManuallyDrop::new(Box::new(Tail(1, 7u8)));
    unsafe { *(&raw mut b as *mut ManuallyDrop<Box<Tail<dyn A>>>) = a };
    let _bad = b;
}
