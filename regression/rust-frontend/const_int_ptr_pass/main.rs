const MAP_FAILED: *mut u8 = !0 as *mut u8;
const HARDWARE: *const u32 = 0x1000 as *const u32;
const NULL: *const u32 = 0 as *const u32;

fn main() {
    assert!(!MAP_FAILED.is_null());
    assert!(MAP_FAILED as usize == usize::MAX);
    assert!(HARDWARE as usize == 0x1000);
    assert!(NULL.is_null());
    assert!(HARDWARE != NULL);
    assert!(!HARDWARE.is_null());
}
