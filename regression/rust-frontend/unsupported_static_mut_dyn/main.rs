static mut D: &'static dyn Fn() -> u8 = &|| 3;

fn main() {
    unsafe {
        assert!(D() == 3);
    }
}
