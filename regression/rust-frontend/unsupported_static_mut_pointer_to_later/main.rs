static mut TARGET: *mut u32 = &raw mut COUNT;
static mut COUNT: u32 = 5;
fn main() {
    unsafe { *TARGET = 6 };
}
