fn show(_d: &dyn std::fmt::Pointer) {}

fn main() {
    show(&&1u8);
}
