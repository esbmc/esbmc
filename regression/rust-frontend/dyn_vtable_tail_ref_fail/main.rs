trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

struct Tail<T: ?Sized>(u8, T);

fn main() {
    let x = Tail(1, 7u8);
    let mut b: &Tail<dyn B> = &x;
    let a: &Tail<dyn A> = &x;
    unsafe { *(&raw mut b as *mut &Tail<dyn A>) = a };
    let _bad = b;
}
