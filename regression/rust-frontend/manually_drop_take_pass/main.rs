use std::mem::ManuallyDrop;

fn main() {
    let x = esbmc::any_u32();
    let mut slot = ManuallyDrop::new(Box::new(x));
    *slot = Box::new(x ^ 1);
    let value: Box<u32> = unsafe { ManuallyDrop::take(&mut slot) };
    assert!(*value == x ^ 1);
}
