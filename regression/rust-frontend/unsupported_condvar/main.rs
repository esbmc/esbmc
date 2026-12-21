use std::sync::Condvar;

fn main() {
    let c = Condvar::new();
    c.notify_one();
}
