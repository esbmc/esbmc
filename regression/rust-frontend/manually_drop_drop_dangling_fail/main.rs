use std::mem::ManuallyDrop;

fn main() {
    let raw = Box::into_raw(Box::new(ManuallyDrop::new(5u32)));
    let slot = unsafe { &mut *raw };
    unsafe { drop(Box::from_raw(raw)) };
    // No drop glue reads the value.
    unsafe { ManuallyDrop::drop(slot) };
}
