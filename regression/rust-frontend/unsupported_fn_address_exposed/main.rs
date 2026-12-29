// Calling `a` as a function that returns a `u8` is undefined behaviour.
fn a(_: u32) {}

fn main() {
    let f: fn(u32) = a;
    let address = &f as *const fn(u32) as *const () as usize;
    // The cast to `*const ()` alone reads nothing.
    let p = address as *const ();
    let q = address as *const fn() -> u8;
    let _ = (p, unsafe { (*q)() });
}
