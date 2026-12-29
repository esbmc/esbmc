#[no_mangle]
static mut SHARED: u8 = 1;
fn read() -> u8 {
    extern "C" {
        static SHARED: u8;
    }
    unsafe { SHARED }
}
fn main() {
    unsafe { SHARED = 2 }
    assert!(read() == 2);
}
