fn main() {
    let mut o = Some(true);
    unsafe { *(o.as_mut().unwrap() as *mut bool as *mut u8) = 2 };
    assert!(o.is_some());
}
