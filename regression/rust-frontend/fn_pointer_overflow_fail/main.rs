fn double(x: u8) -> u8 {
    x * 2
}

fn neg(x: u8) -> u8 {
    0u8.wrapping_sub(x)
}

fn main() {
    let x = esbmc::any_u8();
    let f: fn(u8) -> u8 = if x < 100 { double } else { neg };
    let g = if x > 200 { double } else { f };
    let _ = g(x);
}
