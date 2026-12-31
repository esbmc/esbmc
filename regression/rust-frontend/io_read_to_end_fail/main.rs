use std::io::Read;

fn main() {
    let data = [1, esbmc::any_u8()];
    let mut bytes = Vec::new();
    let mut input: &[u8] = &data;
    let read = input.read_to_end(&mut bytes).unwrap();
    assert!(read == bytes.len());
    assert!(bytes[1] < 200);
}
