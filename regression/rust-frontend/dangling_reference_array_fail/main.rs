fn main() {
    let good = 1u32;
    let mut a = [&good; 3];
    let k = esbmc::any_usize();
    esbmc::assume(k < 3);
    unsafe { *(&raw mut a[k] as *mut usize) = 8 };
    let _b = a;
}
