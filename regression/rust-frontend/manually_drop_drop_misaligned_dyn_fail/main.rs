use std::mem::ManuallyDrop;

trait Value {}
impl Value for u32 {}

fn main() {
    let mut words = [0u64; 2];
    let slot = unsafe { (&raw mut words).cast::<u8>().add(1) }.cast::<ManuallyDrop<u32>>();
    unsafe { ManuallyDrop::drop(&mut *(slot as *mut ManuallyDrop<dyn Value>)) };
}
