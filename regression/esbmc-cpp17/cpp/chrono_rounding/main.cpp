#include <cassert>
#include <chrono>

int main()
{
  using namespace std::chrono;
  milliseconds below(-1500), above(1500);
  assert(floor<seconds>(below).count() == -2);
  assert(ceil<seconds>(below).count() == -1);
  assert(
    ceil<seconds>(above).count() == 2 &&
    ceil<seconds>(seconds(1)).count() == 1);

  // a tie goes to the even number
  assert(round<seconds>(above).count() == 2);
  assert(round<seconds>(milliseconds(2500)).count() == 2);
  assert(round<seconds>(milliseconds(2501)).count() == 3);
  assert(abs(below) == above);

  time_point<steady_clock, milliseconds> t(below);
  assert(floor<seconds>(t).time_since_epoch().count() == -2);
}
