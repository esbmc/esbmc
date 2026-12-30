fn main() {
    let b = esbmc::any_u8();
    assert!([b].to_ascii_lowercase()[0] == (b | 32));
}
