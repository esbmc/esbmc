use std::io::Read;

fn main() {
    let x = esbmc::any_u8();
    let data = [x, 2];
    let mut bytes = vec![9];
    let mut input: &[u8] = &data;
    assert!(input.read_to_end(&mut bytes).unwrap() == 2);
    assert!(input.is_empty());
    assert!(bytes == [9, x, 2]);
}
