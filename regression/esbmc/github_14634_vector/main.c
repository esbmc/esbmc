#include <assert.h>
#include <complex.h>
#include <string.h>

typedef float v4 __attribute__((vector_size(16)));

int main(void)
{
  v4 a = {1, 2, 3, 4}, b = {5, 6, 7, 8};
  memcpy((char *)&b + 4, (char *)&a + 4, 8);
  assert(b[0] == 5 && b[1] == 2 && b[2] == 3 && b[3] == 8);

  double _Complex c = 1.5 + 2.5 * I, d = 4.5;
  memcpy((char *)&d + 8, (char *)&c + 8, 8);
  assert(creal(d) == 4.5 && cimag(d) == 2.5);
}
