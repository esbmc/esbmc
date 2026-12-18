fn pick(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn main() {
    let s = pick(esbmc::any_bool());
    let bytes: &[u8] = unsafe { core::mem::transmute::<&str, &[u8]>(s) };
    assert!(bytes.len() == s.len());
    if bytes.len() == 3 {
        assert!(bytes[0] == b'y' && bytes[1] == b'e' && bytes[2] == b's');
    } else {
        assert!(bytes.len() == 2 && bytes[0] == b'n' && bytes[1] == b'o');
    }
}
