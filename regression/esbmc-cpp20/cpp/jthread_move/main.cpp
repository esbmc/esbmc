#include <cassert>
#include <thread>
#include <utility>

int main()
{
  std::jthread none;
  assert(!none.joinable() && !none.request_stop());

  int result = 0;
  std::jthread worker([&result] { result = 6; });
  none = std::move(worker);
  assert(none.joinable() && !worker.joinable());
  none.join();
  assert(result == 6);
}
