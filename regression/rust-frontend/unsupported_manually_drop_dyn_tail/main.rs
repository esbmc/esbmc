use std::mem::ManuallyDrop;

trait Value {}
impl Value for u32 {}
#[allow(dead_code)]
struct Tagged<T: ?Sized>(u8, T);

fn main() {
    let mut slot = ManuallyDrop::new(Tagged(1, 5u32));
    let value: &mut ManuallyDrop<Tagged<dyn Value>> = &mut slot;
    unsafe { ManuallyDrop::drop(value) };
}
