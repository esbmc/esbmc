fn main() {
    let b: Option<(bool, u16)> = Some((true, 7));
    let x: Option<(bool, u16)> = None;
    let Some(ref r) = b else { return };
    let start = &raw const b as *const u8;
    let field = &raw const r.0 as *const u8;
    let at = unsafe { field.offset_from(start) } as usize;
    let p = &raw const x as *const u8;
    let v = unsafe { *p.add(at) };
    assert!(v == 2);
}
