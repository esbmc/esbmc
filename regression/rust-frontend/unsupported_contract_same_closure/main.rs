fn main() {
    let at_most = |k: u32| move |r: &u32| *r <= k;
    f(at_most(10), at_most(3), 5);
}
fn f<F: Fn(&u32) -> bool>(a: F, b: F, x: u32) -> u32 {
    esbmc::ensures(a);
    esbmc::ensures(b);
    x
}
