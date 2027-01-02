fn main() {
    let mut v = esbmc::any_u32();
    let b = unsafe { Box::from_raw(&mut v as *mut u32) };
    std::mem::forget(b);
}
