use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

async fn log(n: u8) -> u8 {
    dbg!(n)
}
fn main() {
    let n = esbmc::any_u8();
    let mut future = pin!(log(n));
    let mut context = Context::from_waker(Waker::noop());
    if let Poll::Ready(result) = future.as_mut().poll(&mut context) {
        assert!(result != 7);
    }
}
