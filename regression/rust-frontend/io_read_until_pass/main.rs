use std::io::BufRead;

fn main() {
    let x = esbmc::any_u8();
    let data = [x, b'\n', 3];
    let mut input: &[u8] = &data;
    let mut line = Vec::new();
    // The delimiter is read too.
    let first = input.read_until(b'\n', &mut line).unwrap();
    assert!(first == if x == b'\n' { 1 } else { 2 });
    assert!(line[0] == x && line[first - 1] == b'\n');
    assert!(input.len() == 3 - first);
}
