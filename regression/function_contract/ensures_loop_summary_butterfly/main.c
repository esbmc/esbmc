/* The NTT butterfly of mlkem-native: iteration j writes r[j] and r[j + len].
 * The writes of different iterations are disjoint, so one iteration from the
 * entry state proves the ensures without the five loop invariants upstream
 * gives this loop. */
#include <stdint.h>
#define N 32
#define Q 3329
typedef struct
{
  int16_t c[N];
} poly;

static int16_t fqmul(int16_t a, int16_t b)
{
  const int32_t x = (int32_t)a * b;
  const int16_t t = (int16_t)(uint16_t)((uint16_t)x * 62209u);
  return (int16_t)((x - (int32_t)t * Q) >> 16);
}

void butterfly(poly *r, int16_t zeta, unsigned start, unsigned len, int bound)
{
  unsigned q;
  __ESBMC_requires(__ESBMC_is_fresh(r, sizeof(poly)));
  __ESBMC_requires(start < N);
  __ESBMC_requires(1 <= len && len <= N / 2 && start + 2 * len <= N);
  __ESBMC_requires(0 <= bound && bound < INT16_MAX - Q);
  __ESBMC_requires(-Q / 2 < zeta && zeta < Q / 2);
  __ESBMC_requires(__ESBMC_forall(
    &q, !(q < start) || (r->c[q] > -(bound + Q) && r->c[q] < bound + Q)));
  __ESBMC_requires(__ESBMC_forall(
    &q, !(start <= q && q < N) || (r->c[q] > -bound && r->c[q] < bound)));
  __ESBMC_assigns(r->c);
  __ESBMC_ensures(__ESBMC_forall(
    &q,
    !(q < start + 2 * len) || (r->c[q] > -(bound + Q) && r->c[q] < bound + Q)));
  __ESBMC_ensures(__ESBMC_forall(
    &q,
    !(start + 2 * len <= q && q < N) || (r->c[q] > -bound && r->c[q] < bound)));
  for (unsigned j = start; j < start + len; j++)
  {
    int16_t t = fqmul(r->c[j + len], zeta);
    r->c[j + len] = (int16_t)(r->c[j] - t);
    r->c[j] = (int16_t)(r->c[j] + t);
  }
}

int main(void)
{
  poly p;
  int16_t zeta;
  unsigned start, len;
  int bound;
  butterfly(&p, zeta, start, len, bound);
  return 0;
}
