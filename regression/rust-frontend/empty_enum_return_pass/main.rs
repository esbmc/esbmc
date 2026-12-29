enum Empty {}

fn never(x: u8) -> Empty {
    panic!("never {}", x)
}

fn main() {
    let x = esbmc::any_u8();
    if x > 200 && x < 100 {
        match never(x) {}
    }
}
