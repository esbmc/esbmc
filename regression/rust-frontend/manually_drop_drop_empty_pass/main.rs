use std::mem::ManuallyDrop;

fn main() {
    let mut unit = ManuallyDrop::new(());
    unsafe { ManuallyDrop::drop(&mut unit) };
    let mut array = ManuallyDrop::new([0u32; 0]);
    let slice: &mut ManuallyDrop<[u32]> = &mut array;
    unsafe { ManuallyDrop::drop(slice) };
}
