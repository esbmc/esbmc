trait A {
    fn a(&self) -> u8;
}
trait B {
    fn b(&self) -> u8;
}
impl A for u8 {
    fn a(&self) -> u8 {
        *self
    }
}
impl B for u8 {
    fn b(&self) -> u8 {
        !*self
    }
}

fn main() {
    let x = esbmc::any_u8();
    let a: *const dyn A = &raw const x;
    let b: *const dyn B = &raw const x;
    let a: &(dyn A + Sync) = unsafe { *(&raw const a as *const &(dyn A + Sync)) };
    let b: &dyn B = unsafe { *(&raw const b as *const &dyn B) };
    assert!(a.a() == !b.b());
}
