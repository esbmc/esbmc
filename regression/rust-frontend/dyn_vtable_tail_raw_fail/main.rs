trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

struct Tail<T: ?Sized>(u8, T);

fn main() {
    let x = Tail(1, 7u8);
    let _b: *const Tail<dyn B> = &raw const x;
    let a: *const Tail<dyn A> = &raw const x;
    let _bad: *const Tail<dyn B> = unsafe { *(&raw const a as *const *const Tail<dyn B>) };
}
