const MAP_FAILED: *mut u8 = !0 as *mut u8;

fn main() {
    let v = 0 as *mut u8;
    assert!(v == MAP_FAILED);
}
