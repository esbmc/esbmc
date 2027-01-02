// `mem::forget` on an `Option<Box<Box<u8>>>` skips its drop glue, so both of
// its boxes leak (objects 3 and 4); dropping `freed` frees objects 1 and 2.
fn main() {
    let freed = Some(Box::new(Box::new(1u8)));
    let leaked = Some(Box::new(Box::new(esbmc::any_u8())));
    assert!(freed.is_some());
    std::mem::forget(leaked);
}
