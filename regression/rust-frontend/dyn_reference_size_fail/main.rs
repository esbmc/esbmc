trait Bytes {}
impl Bytes for [u8; 2] {}
impl Bytes for [u8; 4] {}

fn main() {
    let a = [0u8; 2];
    let p: *const dyn Bytes = if esbmc::any_bool() {
        &raw const a
    } else {
        a.as_ptr() as *const [u8; 4]
    };
    let _r: &dyn Bytes = unsafe { *(&raw const p as *const &dyn Bytes) };
}
