fn identity(x: u8) -> u8 {
    x
}
const CHECK: fn(u8) -> bool = unsafe { std::mem::transmute(identity as fn(u8) -> u8) };
fn main() {
    let answer = CHECK(7);
    assert!(answer);
}
