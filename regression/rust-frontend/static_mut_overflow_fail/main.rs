static mut TOTAL: u8 = 250;

fn main() {
    let n = esbmc::any_u8();
    esbmc::assume(n < 10);
    unsafe {
        TOTAL += n;
    }
}
