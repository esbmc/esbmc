extern "C" {
    static SHARED: u8;
}
fn read() -> i8 {
    extern "C" {
        static SHARED: i8;
    }
    unsafe { SHARED }
}
fn main() {
    assert!(read() as u8 == unsafe { SHARED });
}
