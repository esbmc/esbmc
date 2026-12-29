#include <stdint.h>
typedef struct { int16_t c[4]; } poly;
int g;
void f(poly *r)
{
  __ESBMC_requires(__ESBMC_is_fresh(r, sizeof(poly)));
  __ESBMC_assigns(*(uint8_t(*)[sizeof(poly)])(r));
  r->c[3] = 1;
  g = 1;
}
