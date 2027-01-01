static mut COUNT: u32 = 5;
static mut TARGET: *mut u32 = &raw mut COUNT;
fn main() {
    let x = esbmc::any_u32();
    unsafe { *TARGET = x };
    assert!(unsafe { COUNT } == 5);
}
