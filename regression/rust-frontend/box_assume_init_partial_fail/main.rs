// Only the third byte has no value.
fn main() {
    let mut b = Box::<[u8; 3]>::new_uninit();
    let p = b.as_mut_ptr() as *mut u8;
    unsafe {
        p.write(1);
        p.add(1).write(2);
    }
    let b = unsafe { b.assume_init() };
    assert!(b[0] == 1 && b[1] == 2);
}
