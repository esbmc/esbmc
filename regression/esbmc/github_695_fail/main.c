// #695: the same store past the end of the block is still caught.
#define _32KB 0x8000
#define UINT64 unsigned long long

int main()
{
  void *Heap = __ESBMC_alloca(_32KB);
  __ESBMC_assume((UINT64)Heap < 0xFF);

  UINT64 var = (UINT64)Heap + _32KB - 2 * sizeof(UINT64);

  for (int i = 0; i < 4; i++)
  {
    UINT64 current_value = i * sizeof(UINT64);
    // i == 2 writes the first word past the end.
    *((UINT64 *)(current_value + var)) = i;
  }

  return 0;
}
