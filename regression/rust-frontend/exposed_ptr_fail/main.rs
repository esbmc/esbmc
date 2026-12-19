fn main() {
    let buf = [esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(buf[0] != buf[1]);
    let b = &raw const buf as *const u8 as usize;
    assert!(unsafe { *((b + 1) as *const u8) } == buf[0]);
}
