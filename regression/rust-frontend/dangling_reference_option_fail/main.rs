fn main() {
    let good = 1u32;
    let mut o = Some(&good);
    let bits = if esbmc::any_bool() { 0 } else { 8usize };
    unsafe { *(&raw mut o as *mut usize) = bits };
    let _p = o;
}
