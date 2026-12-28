fn main() {
    let x;
    if esbmc::any_bool() {
        x = 1u32;
    } else {
        x = 2;
    }
    let p = &raw const x as *mut u32;
    unsafe { p.write(3) };
}
