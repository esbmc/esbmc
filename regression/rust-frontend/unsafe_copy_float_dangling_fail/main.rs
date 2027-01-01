use std::ptr;

fn main() {
    let p = Box::into_raw(Box::new([1.0f32, 2.0])) as *mut f32;
    let mut b = [0.0f32; 2];
    unsafe {
        drop(Box::from_raw(p as *mut [f32; 2]));
        ptr::copy_nonoverlapping(p, b.as_mut_ptr(), 2);
    }
}
