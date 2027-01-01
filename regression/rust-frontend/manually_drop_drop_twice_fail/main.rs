use std::mem::ManuallyDrop;

fn main() {
    let mut slot = ManuallyDrop::new(Box::new(5u32));
    unsafe { ManuallyDrop::drop(&mut slot) };
    unsafe { ManuallyDrop::drop(&mut slot) };
}
