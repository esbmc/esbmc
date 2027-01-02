use std::num::NonZeroU32;
fn one(x: u32) -> NonZeroU32 {
    esbmc::ensures(|r: &NonZeroU32| r.get() == 1);
    NonZeroU32::MIN
}
fn main() {
    one(esbmc::any_u32());
}
