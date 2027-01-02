#include <cassert>
#include <thread>

int main()
{
  bool stopped = false;
  {
    std::jthread worker([&stopped](std::stop_token token) {
      __ESBMC_assume(token.stop_requested());
      stopped = true;
    });
    assert(worker.get_stop_token().stop_possible());
  }
  // The destructor has asked it to stop.
  assert(stopped);
}
