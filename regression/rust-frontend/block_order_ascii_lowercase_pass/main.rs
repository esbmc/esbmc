fn main() {
    let mut buf = [esbmc::any_u8(), esbmc::any_u8()];
    let copy = buf;
    buf.make_ascii_lowercase();
    assert!(buf[0] == copy[0].to_ascii_lowercase());
    assert!(buf[1] == copy[1].to_ascii_lowercase());
    assert!(buf[0] != b'A');
}
