trait A {}
trait B {}
impl A for u8 {}
impl B for u8 {}

fn main() {
    let x = 7u8;
    let a: *const dyn A = &raw const x;
    let mut b: *const dyn B = &raw const x;
    let n = esbmc::any_u8();
    if n == 42 {
        unsafe { *(&raw mut b as *mut *const dyn A) = a };
    }
    let p = &raw const b;
    let _read = unsafe { *p };
}
