/* Copies of a struct split by --scalarize-structs have its padding, as they do
 * without the option. */
#include <string.h>

struct s
{
  char x;
  int y;
};

static struct s zero;

int main(void)
{
  struct s a, b, c, d;
  a.x = 1;
  a.y = 2;
  b = a;
  c = a;
  __ESBMC_assert(!memcmp(&b, &c, sizeof b), "copies of one struct");
  d = zero;
  __ESBMC_assert(((unsigned char *)&d)[1] == 0, "padding of a static struct");
  return 0;
}
