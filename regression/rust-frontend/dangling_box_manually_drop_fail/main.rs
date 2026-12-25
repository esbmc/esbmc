use std::mem::ManuallyDrop;

fn main() {
    let address = 6usize;
    let p = &raw const address as *const ManuallyDrop<Box<u32>>;
    // A box inside a `ManuallyDrop` may dangle, but it is aligned.
    let _m = unsafe { p.read() };
}
