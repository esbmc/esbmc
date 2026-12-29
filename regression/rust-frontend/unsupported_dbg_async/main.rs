use std::future::Future;
use std::pin::pin;
use std::task::{Context, Poll, Waker};

async fn log(n: u8) -> u8 {
    dbg!(n)
}
fn main() {
    let mut future = pin!(log(7));
    let mut context = Context::from_waker(Waker::noop());
    if let Poll::Ready(n) = future.as_mut().poll(&mut context) {
        assert!(n == 7);
    }
}
