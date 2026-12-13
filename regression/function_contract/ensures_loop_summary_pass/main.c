/* The loop calls barrett() and writes through r, so the syntactic array-loop
 * summary declines it. The ensures summary proves one iteration instead. */
#include <stdint.h>
#define N 256
#define Q 3329
typedef struct
{
  int16_t c[N];
} poly;

static int16_t barrett(int16_t a)
{
  const int32_t v = ((1 << 26) + Q / 2) / Q;
  int32_t t = (v * a + (1 << 25)) >> 26;
  t *= Q;
  int16_t r = (int16_t)(a - t);
  return r < 0 ? (int16_t)(r + Q) : r;
}

void poly_reduce(poly *r)
{
  unsigned q;
  __ESBMC_requires(__ESBMC_is_fresh(r, sizeof(poly)));
  __ESBMC_assigns(r->c);
  __ESBMC_ensures(
    __ESBMC_forall(&q, !(q < N) || (r->c[q] >= 0 && r->c[q] < Q)));
  for (unsigned i = 0; i < N; i++)
    r->c[i] = barrett(r->c[i]);
}

int main(void)
{
  poly p;
  poly_reduce(&p);
  return 0;
}
