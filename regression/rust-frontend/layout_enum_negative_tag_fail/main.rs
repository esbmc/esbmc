// -3 as an unsigned byte; the tag is signed.
#[derive(Clone, Copy)]
enum N {
    A = -3,
    B = 100,
}
fn main() {
    let v = [N::A, N::B];
    let n = v[esbmc::any_bool() as usize & 0];
    assert!(n as i64 == 253);
    let _ = v[1];
}
