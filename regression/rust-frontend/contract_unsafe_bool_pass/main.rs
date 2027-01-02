fn choose(flag: bool, x: u8) -> bool {
    esbmc::requires(|| flag || x > 3);
    esbmc::ensures(|r: &bool| *r == (flag && x > 3));
    if flag { both(flag, x > 3) } else { false }
}

fn both(a: bool, b: bool) -> bool {
    a & b
}

fn main() {
    let x = esbmc::any_u8();
    let byte = unsafe { *(&x as *const u8) };
    let flag = esbmc::any_bool();
    choose(flag, byte);
}
