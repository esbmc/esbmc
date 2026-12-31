use std::io::Read;

fn main() {
    let x = esbmc::any_u8();
    let mut input: &[u8] = &[b'a', 0xFF];
    let mut out = String::new();
    let text = input.read_to_string(&mut out);
    assert!(x != 7 || text.is_ok());
}
