fn main() {
    let boxed = Box::new(esbmc::any_u8());
    if *boxed > 3 {
        std::process::exit(0);
    }
}
