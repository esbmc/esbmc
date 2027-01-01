use std::ptr;

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 2);
    let mut b = [0.0f32; 2];
    unsafe { ptr::copy(ptr::null::<f32>(), b.as_mut_ptr(), n) };
}
