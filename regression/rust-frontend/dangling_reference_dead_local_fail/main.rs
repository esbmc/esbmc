fn main() {
    let good = 1u32;
    let mut r = &good;
    {
        let x = 7u32;
        unsafe { *(&raw mut r as *mut *const u32) = &raw const x };
    }
    let s = r;
    let _t = s;
}
