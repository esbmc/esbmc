fn main() {
    let x = 5u32;
    let mut n = 0u32;
    let mut f = move |p: *mut [u32; 2]| {
        n += 1;
        if n == 1 {
            unsafe { *p = [1, 1] };
        }
        x + n
    };
    let p = (&raw mut f).cast::<[u32; 2]>();
    assert!(f(p) == 2);
}
