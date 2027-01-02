macro_rules! square { ($x:ident $($rest:tt)*) => { let $x = $x.wrapping_mul($x); square!($($rest)*); }; () => {}; }
fn f(x: u32) -> u32 {
    esbmc::requires(|| { let v = x; square!(v v v v v v v v v v v v v v v v v v v v v v v v v v v v v v v v); v < 9 });
    x
}
fn main() {
    f(1);
}
