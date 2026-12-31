use std::mem::ManuallyDrop;

fn main() {
    let good = 1u32;
    let mut m = ManuallyDrop::new(&good);
    unsafe { *(&raw mut m as *mut usize) = 0 };
    // It may dangle, but not be null.
    let _n = m;
}
