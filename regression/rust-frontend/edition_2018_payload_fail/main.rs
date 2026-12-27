fn main() {
    if esbmc::any_bool() {
        panic!(5);
    }
}
