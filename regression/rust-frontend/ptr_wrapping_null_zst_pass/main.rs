fn main() {
    let x = esbmc::any_u32();
    let p = &x as *const u32;
    let q = p.wrapping_sub(p.addr() / 4) as *const [u32; 0];
    let z: [u32; 0] = unsafe { q.read() };
    assert!(z.is_empty() && q.is_null());
}
