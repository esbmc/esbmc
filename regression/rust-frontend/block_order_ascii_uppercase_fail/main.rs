fn main() {
    let mut buf = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    buf.make_ascii_uppercase();
    assert!(buf[1] != b'A');
}
