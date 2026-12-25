use std::mem::ManuallyDrop;

fn main() {
    let address = 8usize;
    let p = &raw const address as *const ManuallyDrop<Box<u32>>;
    // A box inside a `ManuallyDrop` may dangle.
    let _m = unsafe { p.read() };
}
