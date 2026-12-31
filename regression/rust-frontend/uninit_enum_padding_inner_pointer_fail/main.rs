struct Typed<'a> {
    value: &'a Option<u16>,
}

struct Bytes {
    value: *const u8,
}

fn main() {
    let x: Option<u16> = None;
    let typed = Typed { value: &x };
    let bytes = &raw const typed as *const Bytes;
    let v = unsafe { *(*bytes).value.add(2) };
    let _v = v;
    let _ = typed.value;
}
