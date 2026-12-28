// #695: a store through (UINT64 *)(off + var), var an integer address, lands in the block.
#include <assert.h>
#define _4KB 0x1000
#define _32KB 0x8000
#define UINT64 unsigned long long

int main()
{
  void *Heap = __ESBMC_alloca(_32KB);
  __ESBMC_assume((UINT64)Heap < 0xFF);

  UINT64 *TabPhy = (UINT64 *)((UINT64)Heap + _4KB);
  UINT64 var = (UINT64)Heap + _4KB;

  for (int i = 0; i < 4; i++)
  {
    UINT64 current_value = i * sizeof(UINT64);
    *((UINT64 *)(current_value + var)) = i;
  }

  for (int i = 0; i < 4; i++)
    assert(TabPhy[i] == i);

  return 0;
}
