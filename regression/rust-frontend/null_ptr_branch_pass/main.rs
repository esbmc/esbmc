fn pick(flag: bool, r: *const u8) -> *const u8 {
    if flag {
        std::ptr::null()
    } else {
        r
    }
}

fn main() {
    let x = 9u8;
    let r: *const u8 = &x;
    let flag = esbmc::any_bool();
    let p = pick(flag, r);
    if p.is_null() {
        assert!(flag);
    } else {
        assert!(!flag);
        assert_eq!(unsafe { *p }, 9);
    }
}
