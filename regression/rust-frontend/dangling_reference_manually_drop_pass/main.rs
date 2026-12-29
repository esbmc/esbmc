use std::mem::ManuallyDrop;

fn main() {
    let good = 1u32;
    let mut m = ManuallyDrop::new(&good);
    unsafe { *(&raw mut m as *mut usize) = 8 };
    // A reference inside a `ManuallyDrop` may dangle.
    let n = m;
    let _k = n;
}
