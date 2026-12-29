use std::ptr;

fn main() {
    let mut a = [0u32; 2];
    let p = unsafe { (a.as_mut_ptr() as *mut u8).add(1) } as *mut u32;
    unsafe { ptr::drop_in_place(p) };
}
