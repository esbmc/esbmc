fn die() -> ! {
    panic!("never returns")
}

fn main() {
    let x = esbmc::any_u8();
    if x == 3 {
        die();
    }
    assert!(x != 3);
}
