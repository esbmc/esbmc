// Collected into the source's allocation; its 9 bytes are not a multiple of the
// 2-byte element, so it is then shrunk to 8.
fn main() {
    let a = [esbmc::any_u8(), esbmc::any_u8(), esbmc::any_u8()];
    let v = vec![[a[0], 7, 1], [a[1], 8, 2], [a[2], 9, 3]];
    let w: Vec<[u8; 2]> = v.into_iter().map(|x| [x[0], x[1]]).collect();
    assert!(w.len() == 3 && w.capacity() == 4);
    assert!(w[0][0] == a[0] && w[2][1] == 9);
    assert!(w[1][0] == a[0]);
}
