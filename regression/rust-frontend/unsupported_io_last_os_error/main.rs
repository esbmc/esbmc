fn main() {
    let e = std::io::Error::last_os_error();
    assert!(e.raw_os_error() == Some(0));
}
