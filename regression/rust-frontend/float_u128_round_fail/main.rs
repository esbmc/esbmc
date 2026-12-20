fn main() {
    // 2^53 + 3 is not a double: it rounds to even, 2^53 + 4.
    assert!(((1u128 << 53) + 3) as f64 == 9007199254740994.0);
}
