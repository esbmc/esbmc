use std::mem::ManuallyDrop;

fn main() {
    let mut a = ManuallyDrop::new([Box::new(1u8), Box::new(2)]);
    let s: *mut [Box<u8>] = &mut a[..];
    unsafe { std::ptr::drop_in_place(s) }
}
