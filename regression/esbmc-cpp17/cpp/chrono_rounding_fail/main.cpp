#include <cassert>
#include <chrono>

int main()
{
  using namespace std::chrono;
  // this is what duration_cast gives
  assert(floor<seconds>(milliseconds(-1500)).count() == -1);
}
