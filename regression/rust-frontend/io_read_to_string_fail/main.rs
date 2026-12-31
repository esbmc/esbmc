use std::io::Read;

fn main() {
    let data = [esbmc::any_u8()];
    let mut input: &[u8] = &data;
    let mut out = String::new();
    let text = input.read_to_string(&mut out);
    assert!(text.is_ok());
}
