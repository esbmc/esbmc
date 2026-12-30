use std::sync::{LazyLock, Mutex};

static LOG: LazyLock<Mutex<String>> = LazyLock::new(|| Mutex::new(String::from("a")));

fn main() {
    LOG.lock().unwrap().push('b');
    assert!(LOG.lock().unwrap().as_str() == "ab");
}
