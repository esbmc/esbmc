use std::sync::Mutex;

static LIMIT: u8 = 9;
static LAST: Mutex<Option<&'static u8>> = Mutex::new(None);

fn main() {
    assert!(LAST.lock().unwrap().is_none());
    if esbmc::any_bool() {
        *LAST.lock().unwrap() = Some(&LIMIT);
    }
    assert!(LAST.lock().unwrap().is_none_or(|v| *v == 9));
}
