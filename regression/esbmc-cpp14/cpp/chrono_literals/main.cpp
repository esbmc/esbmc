#include <cassert>
#include <chrono>

int main()
{
  using namespace std::chrono_literals;
  assert(1h + 30min == 90min);
  assert(2s == 2000ms && 1ms == 1000us && 1us == 1000ns);
  assert((0.5h).count() == 0.5 && 1.5s == 1500ms);

  using namespace std::chrono;
  assert(duration_cast<seconds>(2min).count() == 120);
}
