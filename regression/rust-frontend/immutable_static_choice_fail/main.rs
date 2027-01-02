static X: u32 = 5;

fn main() {
    let mut y = 1;
    let p = if esbmc::any_bool() {
        &raw mut y
    } else {
        &raw const X as *mut u32
    };
    unsafe { *p = 2 };
}
