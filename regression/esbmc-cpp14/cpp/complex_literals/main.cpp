#include <cassert>
#include <complex>

int main()
{
  using namespace std::complex_literals;
  std::complex<double> z = 1.0 + 2i;
  assert(z.real() == 1.0 && z.imag() == 2.0);
  assert((z * 1i).real() == -2.0);
  std::complex<float> f = 2.5if;
  assert(f.real() == 0 && f.imag() == 2.5f);
  std::complex<long double> l = 3il;
  assert(l.imag() == 3.0L);
}
