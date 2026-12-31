use std::io::BufRead;

fn main() {
    let mut input: &[u8] = b"a\nb";
    let mut line = String::new();
    input.read_line(&mut line).unwrap();
    assert!(line == "a\n");
}
