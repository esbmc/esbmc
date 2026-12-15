fn inc(r: &mut u8) {
    *r += 1;
}

fn main() {
    let mut x = esbmc::any_u8();
    let r = &mut x;
    inc(r);
}
