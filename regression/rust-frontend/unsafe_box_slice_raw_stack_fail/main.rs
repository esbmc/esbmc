fn main() {
    let mut x = [esbmc::any_u32(), 1];
    let p: *mut [u32] = &mut x;
    drop(unsafe { Box::from_raw(p) });
}
