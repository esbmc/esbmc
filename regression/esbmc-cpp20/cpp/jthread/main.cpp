#include <cassert>
#include <thread>

int main()
{
  int result = 0;
  {
    std::jthread worker([&result](int n) { result = n; }, 5);
    assert(worker.joinable());
  }
  // The destructor has joined it.
  assert(result == 5);
}
