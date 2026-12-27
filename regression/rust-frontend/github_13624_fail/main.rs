async fn f(x: u8) -> u8 {
    assert!(x != 7);
    x
}
fn main() {
    let mut f = Box::pin(f(esbmc::any_u8()));
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    let _ = std::future::Future::poll(f.as_mut(), &mut cx);
}
