// esbmc#12258: byte_add leaves a zero-sized allocation; ESBMC reports SUCCESSFUL.
fn main() {
    let buf = [(); 8];
    let base = &raw const buf as *const ();
    let p = unsafe { base.add(3) };
    let r = unsafe { p.byte_add(1) };
    let _ = r;
}
