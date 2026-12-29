fn main() {
    let bytes = [esbmc::any_u8(), esbmc::any_u8()];
    esbmc::assume(bytes.iter().all(|b| *b < 128));
    let s = core::str::from_utf8(&bytes).unwrap();
    let found = s.rfind('b');
    let mut expected = None;
    let mut i = 0;
    while i < 2 {
        if bytes[i] == b'b' && expected.is_none() {
            expected = Some(i);
        }
        i += 1;
    }
    assert_eq!(found, expected);
}
