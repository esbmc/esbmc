fn main() {
    assert!(3 | 5 == 7);
    assert!(7 & 9 == 1);
    assert!(9 ^ 7 == 14);
    assert!(!8 ^ !0 == 8);
    let a = esbmc::any_u32();
    let b = esbmc::any_u32();
    assert!((a & b) | (a ^ b) == a | b);
    assert!(!(a | b) == !a & !b);
    let x = esbmc::any_i8();
    assert!(x == i8::MIN || !x == -x - 1);
    let p = esbmc::any_bool();
    let q = esbmc::any_bool();
    let c = p ^ q;
    assert!((p == q && !c) || (p != q && c));
    assert!((p & q) == (p && q) && (p | q) == (p || q));
}
