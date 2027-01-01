fn main() {
    let b = esbmc::any_u8();
    let upper = [b, b'z'].to_ascii_uppercase();
    assert!(upper[1] == b'Z');
    assert!(upper[0] == if b >= b'a' && b <= b'z' { b - 32 } else { b });
    let lower = [b].to_ascii_lowercase();
    assert!(lower[0] == if b >= b'A' && b <= b'Z' { b + 32 } else { b });
}
