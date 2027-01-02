use std::ptr::NonNull;

trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

fn main() {
    let mut x = 7u8;
    let _b: NonNull<dyn B> = NonNull::from(&mut x);
    let a: NonNull<dyn A> = NonNull::from(&mut x);
    let _bad: NonNull<dyn B> = unsafe { *(&raw const a as *const NonNull<dyn B>) };
}
