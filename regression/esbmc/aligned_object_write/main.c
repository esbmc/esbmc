/* An object not defined const may be written through a pointer whose const
 * was cast away (C11 6.7.3p6). */
_Alignas(16) static char buf[16];

int main(void)
{
  unsigned i;
  __ESBMC_assume(i < 4);
  const char *p = buf;
  *(int *)(p + 4 * i) = 7;
  __ESBMC_assert(*(int *)&buf[4 * i] == 7, "the write is seen");
  return 0;
}
