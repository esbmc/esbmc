fn main() {
    let mut steps = 0u8;
    loop {
        if steps == 5 {
            std::process::exit(3);
        }
        steps += 1;
        assert!(steps < 6);
    }
}
