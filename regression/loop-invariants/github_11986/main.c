/* GitHub #11986: a 4096-bit pointee is within the havoc cover. */
#include <stdint.h>
#define N 256
#define Q 3329
typedef struct { int16_t c[N]; } poly;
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
  unsigned qk;
  __ESBMC_requires(__ESBMC_is_fresh(r, sizeof(poly)));
  __ESBMC_assigns(r->c);
  __ESBMC_ensures(__ESBMC_forall(&qk, !(qk < N) || (r->c[qk] >= 0 && r->c[qk] < Q)));
  unsigned i = 0, j;
  __ESBMC_loop_invariant(
    i <= N && __ESBMC_forall(&j, !(j < i) || (r->c[j] >= 0 && r->c[j] < Q)));
  __ESBMC_loop_assigns(i, r->c);
  while (i < N)
  {
    r->c[i] = barrett(r->c[i]);
    i++;
  }
}
int main(void) { poly p; poly_reduce(&p); return 0; }
