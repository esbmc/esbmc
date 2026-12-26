fn digit(n: u8) -> u8 {
    if n < 10 {
        b'0' + n
    } else {
        b'a' + n - 10
    }
}
fn main() {
    let n = esbmc::any_u8();
    let s = format!("{n:02x}");
    assert!(s.len() == 2);
    assert!(s.as_bytes()[0] == digit(n / 16) && s.as_bytes()[1] == digit(n % 16));
}
