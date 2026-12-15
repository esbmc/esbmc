fn main() {
    let x = esbmc::any_u8();
    if x > 100 {
        // The argument is evaluated before the panic, and overflows first.
        panic!("x * 3 = {}", x * 3);
    }
}
