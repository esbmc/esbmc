use std::mem::ManuallyDrop;

fn main() {
    let drop: unsafe fn(&mut ManuallyDrop<Box<u8>>) = ManuallyDrop::drop;
    let mut slot = ManuallyDrop::new(Box::new(1));
    unsafe { drop(&mut slot) };
}
