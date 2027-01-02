fn main() {
    let x = 1u32;
    let mut y = 2u32;
    let p = if esbmc::any_bool() {
        &raw const x as *mut u32
    } else {
        &raw mut y
    };
    unsafe { *p = 3 };
}
