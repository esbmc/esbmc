struct Entry {
    id: u8,
    value: Result<bool, Box<u32>>,
}

fn main() {
    let x = esbmc::any_u8();
    esbmc::assume(x < 2);
    let mut entry = Box::new(Entry {
        id: 3,
        value: Ok(false),
    });
    if let Ok(b) = &mut entry.value {
        unsafe { *(b as *mut bool as *mut u8) = x };
    }
    let entry = *entry;
    assert!(entry.id == 3 && matches!(entry.value, Ok(_)));
}
