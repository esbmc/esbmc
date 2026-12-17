#include <stdlib.h>

int main()
{
  void *data_rgn_base = malloc(nondet_uint());
  __ESBMC_init_object(data_rgn_base);
  return 0;
}
