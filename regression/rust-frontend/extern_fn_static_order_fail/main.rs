extern "C" {
    static mut FIRST: u8;
    static mut SECOND: i16;
    fn update(by: i32) -> bool;
}

fn main() {
    unsafe {
        FIRST = 1;
        SECOND = 2;
        if update(4) {
            assert!(FIRST != 40 || SECOND != -300);
        }
    }
}
