trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

fn main() {
    let _b: Box<dyn B> = Box::new(1u8);
    let a: Box<dyn A> = Box::new(2u8);
    let p = Box::into_raw(a);
    let _r: Box<dyn B> = unsafe { std::ptr::read(&raw const p as *const Box<dyn B>) };
}
