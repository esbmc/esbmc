use std::mem::MaybeUninit;

fn main() {
    let mut a = MaybeUninit::<[[u8; 2]; 2]>::uninit();
    let row = a.as_mut_ptr() as *mut [u8; 2];
    unsafe { row.write([1, 2]) };
    let a = unsafe { &*a.as_ptr() };
    // The first rows differ, but core reads the bytes of all.
    let _ = *a == [[1, 3], [3, 4]];
}
