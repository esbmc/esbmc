enum Void {}

fn main() {
    let x = 0u8;
    let p = &raw const x;
    let _r: &Void = unsafe { *(&raw const p as *const &Void) };
}
