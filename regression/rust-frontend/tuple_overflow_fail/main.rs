fn total(t: (u8, u8)) -> u8 {
    t.0 + t.1
}

fn main() {
    let t = (esbmc::any_u8(), esbmc::any_u8());
    let _ = total(t);
}
