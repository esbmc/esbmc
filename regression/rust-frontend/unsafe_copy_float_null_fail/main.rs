use std::ptr;

fn copy(from: *const f32, to: &mut [f32; 2], n: usize) {
    unsafe { ptr::copy(from, to.as_mut_ptr(), n) };
}

fn main() {
    let n = esbmc::any_usize();
    esbmc::assume(n <= 2);
    let mut b = [0.0f32; 2];
    copy(ptr::null(), &mut b, n);
}
