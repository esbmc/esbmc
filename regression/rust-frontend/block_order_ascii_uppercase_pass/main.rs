fn main() {
    let mut buf = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let copy = buf;
    buf.make_ascii_uppercase();
    assert!(buf[2] == copy[2].to_ascii_uppercase());
    assert!(buf[0] != b'a');
}
