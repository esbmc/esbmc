fn add(total: &mut u32, x: u8) {
    *total += x as u32;
}

fn twice(f: &mut dyn FnMut(&mut u32, u8), total: &mut u32, x: u8) {
    f(total, x);
    f(total, x);
}

fn main() {
    let x = esbmc::any_u8();
    let mut total = 0;
    let mut f: fn(&mut u32, u8) = add;
    twice(&mut f, &mut total, x);
    assert!(total == x as u32);
}
