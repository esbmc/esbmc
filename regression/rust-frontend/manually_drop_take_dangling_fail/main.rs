use std::mem::ManuallyDrop;

fn main() {
    let slot = Box::into_raw(Box::new(ManuallyDrop::new(5u32)));
    unsafe { drop(Box::from_raw(slot)) };
    let value = unsafe { ManuallyDrop::take(&mut *slot) };
    assert!(value == value);
}
