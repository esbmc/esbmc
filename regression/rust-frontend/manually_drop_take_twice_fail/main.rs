use std::mem::ManuallyDrop;

fn main() {
    let mut slot = ManuallyDrop::new(Box::new(5u32));
    let first = unsafe { ManuallyDrop::take(&mut slot) };
    drop(first);
    let second = unsafe { ManuallyDrop::take(&mut slot) };
    drop(second);
}
