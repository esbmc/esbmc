const HARDWARE: *const u32 = 0x1000 as *const u32;

fn main() {
    let v = unsafe { *HARDWARE };
    assert!(v != 77);
}
