fn main() {
    let bytes = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(bytes[0] < 128 && bytes[1] < 128 && bytes[2] < 128);
    let text: &str = unsafe { &*(&bytes[..] as *const [u8] as *const str) };
    assert!(text.rsplitn(2, "a").count() <= 1);
}
