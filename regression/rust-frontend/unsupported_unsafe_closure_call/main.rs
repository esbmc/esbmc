fn main() {
    let b = [esbmc::any_u8()];
    let s = unsafe { (|| std::str::from_utf8_unchecked(&b))() };
    assert!(s.len() == 1);
}
