static X: [u32; 2] = [5, 6];

fn main() {
    let a = [1u32, 2];
    let n = esbmc::any_usize();
    esbmc::assume(n <= 2);
    unsafe { std::ptr::copy_nonoverlapping(a.as_ptr(), &raw const X as *mut u32, n) };
}
