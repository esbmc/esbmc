enum Empty {}

fn never(x: u8) -> Empty {
    panic!("never {}", x)
}

fn main() {
    let x = esbmc::any_u8();
    if x == 3 {
        match never(x) {}
    }
}
