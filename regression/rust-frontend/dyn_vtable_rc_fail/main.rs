use std::mem::ManuallyDrop;
use std::rc::Rc;

trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

fn main() {
    let mut b: ManuallyDrop<Rc<dyn B>> = ManuallyDrop::new(Rc::new(7u8));
    let a: ManuallyDrop<Rc<dyn A>> = ManuallyDrop::new(Rc::new(7u8));
    unsafe { *(&raw mut b as *mut ManuallyDrop<Rc<dyn A>>) = a };
    let _bad = b;
}
