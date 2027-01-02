trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

#[derive(Clone, Copy)]
struct Holder<P>(u8, P);

fn main() {
    let mut x = 7u8;
    let _b: *mut dyn B = &raw mut x;
    let a: Holder<*mut dyn A> = Holder(1, &raw mut x);
    let bad: Holder<*mut dyn B> = unsafe { *(&raw const a as *const Holder<*mut dyn B>) };
    assert!(bad.0 == 1);
}
