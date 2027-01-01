/* As aligned_object_write, but the object is defined const (C11 6.7.3p6). */
_Alignas(16) static const char buf[16];

int main(void)
{
  unsigned i;
  __ESBMC_assume(i < 4);
  const char *p = buf;
  *(int *)(p + 4 * i) = 7;
  return 0;
}
