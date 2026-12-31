fn main() {
    if esbmc::any_bool() {
        "ab".repeat(usize::MAX);
    }
}
