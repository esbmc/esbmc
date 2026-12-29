trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

fn main() {
    let x = 7u8;
    let _b: &dyn B = &x;
    let p: *const dyn A = &raw const x;
    let _r: &dyn B = unsafe { *(&raw const p as *const &dyn B) };
}
