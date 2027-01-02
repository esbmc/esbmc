fn check(x: u8) -> u8 {
    if x > 200 {
        panic!("x = {:#x} is above {:>3}", x, 200);
    }
    x
}

fn main() {
    let x = esbmc::any_u8();
    let y = check(x);
    assert!(y <= 200, "y = {y}");
}
