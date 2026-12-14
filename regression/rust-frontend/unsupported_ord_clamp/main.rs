fn main() {
    let a = esbmc::any_i32();
    // Ord::clamp asserts min <= max with a formatted message.
    let c = a.clamp(-5, 5);
    assert!(c >= -5 && c <= 5);
}
