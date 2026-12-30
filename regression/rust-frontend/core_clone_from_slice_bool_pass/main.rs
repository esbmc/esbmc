fn main() {
    let x = esbmc::any_bool();
    let mut to = [false; 3];
    to[..2].clone_from_slice(&[x, true]);
    assert!(to[0] == x && to[1] && !to[2]);
}
