use std::io::Write;

fn main() {
    let mut out: Vec<u8> = Vec::new();
    write!(out, "{}", esbmc::any_u8()).unwrap();
    assert!(!out.is_empty());
}
