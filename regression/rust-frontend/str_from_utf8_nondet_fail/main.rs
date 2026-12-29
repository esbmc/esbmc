fn main() {
    let a = esbmc::any_u8();
    let two = [0xC3u8, a];
    assert!(std::str::from_utf8(&two).is_ok());
}
