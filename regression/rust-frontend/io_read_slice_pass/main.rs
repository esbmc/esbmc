use std::io::{BufRead, Read};

fn main() {
    let x = esbmc::any_u8();
    let data = [x, 1, 2, 3, 4];
    let mut input: &[u8] = &data;
    let mut one = [0u8; 1];
    assert!(input.read(&mut one).unwrap() == 1);
    assert!(one[0] == x);
    let mut two = [0u8; 2];
    input.by_ref().read_exact(&mut two).unwrap();
    assert!(two == [1, 2]);
    assert!(input.fill_buf().unwrap() == [3, 4]);
    input.consume(1);
    // Reads less than asked at the end, then nothing.
    assert!(input.read(&mut two).unwrap() == 1);
    assert!(two == [4, 2]);
    assert!(input.read(&mut two).unwrap() == 0);
}
