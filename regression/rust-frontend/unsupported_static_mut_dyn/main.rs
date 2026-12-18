static mut D: Option<&'static dyn Fn() -> u8> = None;
fn main() {
    unsafe {
        assert!(D.is_none());
    }
}
