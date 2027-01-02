use std::io::BufRead;

fn main() {
    let data = [1, esbmc::any_u8(), 3];
    let mut input: &[u8] = &data;
    let mut line = Vec::new();
    let read = input.read_until(b'\n', &mut line).unwrap();
    assert!(read == 3);
}
