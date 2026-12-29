fn a() -> u8 {
    7
}

fn main() {
    let p = a as *const u8;
    let byte = unsafe { *p };
    assert!(byte == byte);
}
