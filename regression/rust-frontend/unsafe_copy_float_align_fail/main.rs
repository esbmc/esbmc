use std::ptr;

fn main() {
    let a = [0u32; 4];
    let mut b = [0.0f64; 1];
    unsafe {
        let p = a.as_ptr() as *const u8;
        ptr::copy_nonoverlapping(p.add(4 - p as usize % 8) as *const f64, b.as_mut_ptr(), 1)
    };
}
