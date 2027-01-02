fn bump(p: usize) -> u32 {
    esbmc::ensures(|r: &u32| *r == 1);
    let q = &p as *const usize as *const *mut u32;
    unsafe { **q = 7 };
    1
}
fn main() {
    let mut x = 0u32;
    bump(&mut x as *mut u32 as usize);
    assert!(x == 0);
}
