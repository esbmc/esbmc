fn main() {
    let mut o = Some(Some(true));
    unsafe { *(&raw mut o as *mut u8) = 255 };
    assert!(matches!(o, Some(None)));
}
