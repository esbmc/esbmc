trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

fn main() {
    let x = 7u8;
    let _b: *const dyn B = &raw const x;
    let a: *const dyn A = &raw const x;
    let _bad: *const dyn B = unsafe { *(&raw const a as *const *const dyn B) };
}
