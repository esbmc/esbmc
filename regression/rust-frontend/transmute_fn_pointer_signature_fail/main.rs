// `()` and `u8` have one representation in the lowering, not in Rust.
fn a() {}

fn main() {
    let pointer = a as *const ();
    let f = unsafe { std::mem::transmute::<*const (), fn() -> u8>(pointer) };
    let _ = f();
}
