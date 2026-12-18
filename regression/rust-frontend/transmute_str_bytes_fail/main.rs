fn pick(b: bool) -> &'static str {
    if b { "yes" } else { "no" }
}

fn main() {
    let s = pick(esbmc::any_bool());
    let bytes: &[u8] = unsafe { core::mem::transmute::<&str, &[u8]>(s) };
    assert!(bytes[1] == b'e');
}
