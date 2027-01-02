fn is_digit(x: u8) -> bool {
    x >= 48 && x <= 57
}

fn larger(a: i32, b: i32) -> i32 {
    esbmc::requires(|| a > -1000 && b != 0);
    esbmc::ensures(|r: &i32| *r >= a && *r >= b && (*r == a || *r == b));
    if a >= b { b } else { b }
}

fn digit(x: u8) -> Option<u8> {
    if is_digit(x) { Some(value(x)) } else { None }
}

fn value(x: u8) -> u8 {
    esbmc::requires(|| is_digit(x));
    esbmc::ensures(|r: &u8| match *r { 0..=9 => *r + 48 == x, _ => false });
    x - 48
}

fn main() {
    let (a, b) = (esbmc::any_i32(), esbmc::any_i32());
    esbmc::assume(a > -1000 && b != 0);
    let r = larger(a, b);
    assert!(r >= b);
    let x = esbmc::any_u8();
    if let Some(d) = digit(x) {
        assert!(d < 10);
    }
}
