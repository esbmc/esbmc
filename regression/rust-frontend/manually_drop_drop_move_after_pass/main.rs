use std::mem::ManuallyDrop;

fn main() {
    let x = esbmc::any_u32();
    let mut slot = ManuallyDrop::new(Box::new(x));
    unsafe { ManuallyDrop::drop(&mut slot) };
    // A `ManuallyDrop` may hold a dangling box while it is moved or overwritten.
    let mut moved = slot;
    moved = { let _old = moved; ManuallyDrop::new(Box::new(7)) };
    assert!(**moved == 7);
}
