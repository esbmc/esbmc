trait Shape {}
impl Shape for u16 {}

fn main() {
    let a = [0u32; 2];
    let p: *const dyn Shape = unsafe { a.as_ptr().byte_add(1) } as *const u16;
    let _r: &dyn Shape = unsafe { *(&raw const p as *const &dyn Shape) };
}
