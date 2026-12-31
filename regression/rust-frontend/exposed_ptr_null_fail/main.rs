fn main() {
    let a = esbmc::any_usize();
    esbmc::assume(a == 0);
    let _v = unsafe { *(a as *const u8) };
}
