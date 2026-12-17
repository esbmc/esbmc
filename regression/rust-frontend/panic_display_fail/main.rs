fn main() {
    let x = esbmc::any_u8();
    let y = x / 4;
    if y == 60 {
        panic!("{}", y);
    }
}
