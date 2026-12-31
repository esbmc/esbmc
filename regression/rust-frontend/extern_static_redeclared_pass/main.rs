extern "C" {
    static mut SHARED: u8;
}
fn bump() {
    extern "C" {
        static mut SHARED: u8;
    }
    unsafe { SHARED = SHARED.wrapping_add(1) }
}
fn main() {
    let before = unsafe { SHARED };
    bump();
    assert!(unsafe { SHARED } == before.wrapping_add(1));
}
