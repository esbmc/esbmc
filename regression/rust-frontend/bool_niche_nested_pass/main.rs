fn byte(o: &Option<Option<bool>>) -> u8 {
    unsafe { *(o as *const Option<Option<bool>> as *const u8) }
}
fn main() {
    let b = esbmc::any_bool();
    assert!(byte(&Some(Some(b))) == b as u8);
    assert!(byte(&Some(None)) == 2);
    assert!(byte(&None) == 255);
}
