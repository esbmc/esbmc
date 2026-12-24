/* 65536 elements: unwinding would not finish, one iteration does. */
#include <stdint.h>
#define N 65536
#define Q 3329
int16_t c[N];

static int16_t barrett(int16_t a)
{
  const int32_t v = ((1 << 26) + Q / 2) / Q;
  int32_t t = (v * a + (1 << 25)) >> 26;
  t *= Q;
  int16_t r = (int16_t)(a - t);
  return r < 0 ? (int16_t)(r + Q) : r;
}

void reduce_all(void)
{
  unsigned q;
  __ESBMC_assigns(c);
  __ESBMC_ensures(__ESBMC_forall(&q, !(q < N) || (c[q] >= 0 && c[q] < Q)));
  for (unsigned i = 0; i < N; i++)
    c[i] = barrett(c[i]);
}

int main(void)
{
  reduce_all();
  return 0;
}
