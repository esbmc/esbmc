trait A {}
impl A for u8 {}

fn main() {
    let x = 7u8;
    let _a: *const dyn A = &raw const x;
    let words = [8, esbmc::any_usize()];
    let _bad = unsafe { *(&raw const words as *const *const dyn A) };
}
