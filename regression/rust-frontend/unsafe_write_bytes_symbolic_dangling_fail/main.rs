fn dangling() -> *mut u32 {
    let mut x = [0u32; 4];
    x.as_mut_ptr()
}

fn main() {
    let c = esbmc::any_usize();
    esbmc::assume(c <= 4);
    let p = dangling();
    unsafe { p.write_bytes(0, c) };
}
