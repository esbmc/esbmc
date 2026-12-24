// Calling `a` as a function that returns a `u8` is undefined behaviour.
fn a(_: u32) {}

fn main() {
    let f: fn(u32) = a;
    let p = &f as *const fn(u32) as *const fn() -> u8;
    let g = unsafe { *p };
    let _ = g();
}
