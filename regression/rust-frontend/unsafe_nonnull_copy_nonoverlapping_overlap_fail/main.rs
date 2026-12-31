use std::ptr::NonNull;

fn main() {
    let mut a = [1u8, 2, 3, 4];
    let p = NonNull::new(a.as_mut_ptr()).unwrap();
    unsafe { p.copy_to_nonoverlapping(p.add(1), 2) };
    assert!(a[1] == 1);
}
