fn main() {
    let a = esbmc::any_i32();
    // Ord::clamp's formatted assert!(min <= max) inlines fmt::Argument.
    let c = a.clamp(-5, 5);
    assert!(c >= -5 && c <= 5);
}
