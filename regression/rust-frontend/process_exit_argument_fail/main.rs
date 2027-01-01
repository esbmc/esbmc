fn status(x: u8) -> u8 {
    x + 1
}

fn main() {
    std::process::exit(status(esbmc::any_u8()).into());
}
