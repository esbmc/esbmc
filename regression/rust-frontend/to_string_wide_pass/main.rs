// The number that `text` spells without leading zeros, in at most 6 bytes.
fn read(text: &str) -> i32 {
    let bytes = text.as_bytes();
    let negative = bytes[0] == b'-';
    let start = usize::from(negative);
    assert!(bytes[start] != b'0' || bytes.len() == 1);
    let mut n = 0;
    let mut i = 0;
    while i < 6 {
        if start <= i && i < bytes.len() {
            assert!(bytes[i].is_ascii_digit());
            n = n * 10 + i32::from(bytes[i] - b'0');
        }
        i += 1;
    }
    if negative {
        -n
    } else {
        n
    }
}
fn main() {
    let a = esbmc::any_i16();
    esbmc::assume(-1010 < a && a < -990);
    assert!(a.to_string().len() <= 6);
    assert!(read(&a.to_string()) == i32::from(a));
}
