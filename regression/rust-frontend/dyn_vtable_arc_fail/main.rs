use std::mem::ManuallyDrop;
use std::sync::Arc;

trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

fn main() {
    let mut b: ManuallyDrop<Arc<dyn B>> = ManuallyDrop::new(Arc::new(7u8));
    let a: ManuallyDrop<Arc<dyn A>> = ManuallyDrop::new(Arc::new(7u8));
    unsafe { *(&raw mut b as *mut ManuallyDrop<Arc<dyn A>>) = a };
    let _bad = b;
}
