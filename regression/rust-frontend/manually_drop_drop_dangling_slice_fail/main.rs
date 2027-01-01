use std::mem::ManuallyDrop;

fn main() {
    let raw = Box::into_raw(Box::new(ManuallyDrop::new([5u32, 6])));
    let slot: &mut ManuallyDrop<[u32]> = unsafe { &mut *raw };
    unsafe { drop(Box::from_raw(raw)) };
    unsafe { ManuallyDrop::drop(slot) };
}
