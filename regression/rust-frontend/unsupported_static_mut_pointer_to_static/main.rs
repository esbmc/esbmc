static VALUE: u32 = 5;
static mut TARGET: *const u32 = &raw const VALUE;
fn main() {
    assert!(unsafe { *TARGET } == 5);
}
