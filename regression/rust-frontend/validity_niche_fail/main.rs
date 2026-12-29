fn main() {
    let x = 0xD800u32;
    let option = unsafe { *(&x as *const u32 as *const Option<char>) };
    let _copy = option;
}
