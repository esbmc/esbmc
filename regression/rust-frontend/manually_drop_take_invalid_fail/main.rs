use std::mem::ManuallyDrop;

fn main() {
    let mut byte = esbmc::any_u8();
    let slot = (&raw mut byte).cast::<ManuallyDrop<bool>>();
    let value = unsafe { ManuallyDrop::take(&mut *slot) };
    assert!(value || !value);
}
