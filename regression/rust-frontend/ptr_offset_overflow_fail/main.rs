fn main() {
    let a = [0i32; 5];
    let p: *const i32 = &a[0];
    let _q = unsafe { p.offset(isize::MAX) };
}
