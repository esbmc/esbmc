use std::io::Write;

fn main() {
    let x = esbmc::any_u8();
    let mut v = Vec::new();
    v.write_all(&[x, 2]).unwrap();
    if x == 7 {
        v.write_all(&[x]).unwrap();
    }
    assert!(v.len() == 2);
}
