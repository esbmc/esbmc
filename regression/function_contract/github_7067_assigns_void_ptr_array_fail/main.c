/* An array converted to void * is havocked whole (#7067). */
void wipe(void *p)
{
  __ESBMC_assigns(p);
  __ESBMC_ensures(1);

  ((int *)p)[2] = 0;
}

int main(void)
{
  int b[4] = {7, 7, 7, 7};
  wipe(b);
  __ESBMC_assert(b[2] == 7, "wipe zeroed b[2], so this must be reported");
  return 0;
}
