fn clear_low(x: u32) -> u32 {
    esbmc::ensures(|result: &u32| *result as u8 == 0);
    esbmc::ensures(|result: &u32| *result as i32 >= 0 || x as i32 <= -1);
    x & !0x7F
}

fn main() {
    let x = esbmc::any_u32();
    clear_low(x);
}
