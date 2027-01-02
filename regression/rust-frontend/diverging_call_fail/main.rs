fn die(code: u8) -> ! {
    panic!("died with a code {}", code)
}

fn pick(x: u8) -> u8 {
    if x < 10 {
        x + 1
    } else {
        die(x)
    }
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 11);
    assert!(pick(x) == x + 1);
}
