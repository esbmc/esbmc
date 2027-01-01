use std::mem::ManuallyDrop;

fn main() {
    let x = esbmc::any_u32();
    let mut slot = ManuallyDrop::new(Box::new(x));
    assert!(**slot == x);
    unsafe { ManuallyDrop::drop(&mut slot) };
}
