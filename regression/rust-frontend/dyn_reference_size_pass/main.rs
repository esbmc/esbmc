trait Bytes {
    fn last(&self) -> u8;
}
impl Bytes for [u8; 2] {
    fn last(&self) -> u8 {
        self[1]
    }
}
impl Bytes for [u8; 4] {
    fn last(&self) -> u8 {
        self[3]
    }
}

fn main() {
    let short = [esbmc::any_u8(); 2];
    let long = [esbmc::any_u8(); 4];
    let first = esbmc::any_bool();
    let p: *const dyn Bytes = if first {
        &raw const short
    } else {
        &raw const long
    };
    let r: &dyn Bytes = unsafe { *(&raw const p as *const &dyn Bytes) };
    assert!(r.last() == if first { short[0] } else { long[0] });
}
