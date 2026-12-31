use std::num::NonZero;

fn main() {
    let x = esbmc::any_u32();
    let n = unsafe { *(&x as *const u32 as *const NonZero<u32>) };
    assert!(n.get() == x);
}
