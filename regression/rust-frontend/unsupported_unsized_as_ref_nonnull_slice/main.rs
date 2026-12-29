use core::ptr::NonNull;

fn main() {
    let mut a = [1u8, 2, 3];
    let p = NonNull::from(&mut a[..]);
    // `NonNull::as_ref` of a slice is not lowered: its range is not checked.
    assert!(unsafe { p.as_ref() }.len() == 3);
}
