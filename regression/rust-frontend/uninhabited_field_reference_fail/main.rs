fn main() {
    let x = 0u8;
    let p = &raw const x;
    let _r = unsafe { *(&raw const p as *const &(u8, std::convert::Infallible)) };
}
