fn main() {
    let n = esbmc::any_u8();
    let s = format!("{n}");
    let digits = if n >= 100 {
        3
    } else if n >= 10 {
        2
    } else {
        1
    };
    assert!(s.len() == digits);
    assert!(s.as_bytes()[digits - 1] == b'0' + n % 10);
}
