use std::ptr;

fn main() {
    let a = [0u16; 2];
    let p = unsafe { (a.as_ptr() as *const u8).add(1) } as *const u16;
    let _ = unsafe { ptr::read_volatile(p) };
}
