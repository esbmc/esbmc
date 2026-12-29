fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x == 0);
    let _y = x - 1;
}
