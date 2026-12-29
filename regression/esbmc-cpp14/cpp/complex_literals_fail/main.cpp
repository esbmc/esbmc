#include <cassert>
#include <complex>

int main()
{
  using namespace std::complex_literals;
  assert(1i * 1i == 1.0);
}
