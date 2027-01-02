use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

// Pending once, then ready.
struct Yield(bool);
impl Future for Yield {
    type Output = u8;
    fn poll(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<u8> {
        if self.0 {
            return Poll::Ready(3);
        }
        self.0 = true;
        Poll::Pending
    }
}

async fn f(x: u8) -> u8 {
    assert!(false);
    x
}

fn main() {
    // A future does nothing until it is polled.
    let f = f(esbmc::any_u8());
    drop(f);
    let _ = Yield(false);
    let _: Option<(Pin<&mut Yield>, Poll<u8>, Context, Waker)> = None;
}
